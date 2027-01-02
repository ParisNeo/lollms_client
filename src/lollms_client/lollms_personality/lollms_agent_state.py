from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import re
import sys
import uuid
import traceback
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Union, TYPE_CHECKING

from ascii_colors import ASCIIColors, trace_exception

try:
    from lollms_client.lollms_types import MSG_TYPE, EventMode
except ImportError:
    class MSG_TYPE:
        MSG_TYPE_CHUNK = "chunk"
        MSG_TYPE_INFO = "info"
        MSG_TYPE_NEW_MESSAGE = "new_message"
        MSG_TYPE_THOUGHT_CHUNK = "thought"

try:
    from lollms_client.lollms_memory import FailureMemory
except ImportError:
    class FailureMemory:
        def __init__(self):
            self.failures = []
            self._signatures = set()
        def record_failure_by_signature(self, sig, error):
            self.failures.append({"signature": sig, "error": error})
            self._signatures.add(sig)


_BASE64_RE = re.compile(r'^[A-Za-z0-9+/=\s]{500,}$')
_BINARY_BLOB_KEYS = {
    "plot_b64", "image_b64", "audio_b64", "video_b64", "file_b64",
    "screenshot_b64", "pdf_b64", "thumbnail_b64", "base64",
    "binary", "raw_image", "image_data", "raw_data",
    "images", "image_media_types",
}

def _calculate_dynamic_tool_char_limit(client: Optional[Any] = None) -> int:
    """
    Calculates the maximum allowed characters for a tool result based on the LLM's context size.
    Uses 25% of the context window, capped at 50,000 chars to preserve conversation space.
    Falls back to 12,000 chars if context size is unavailable.
    """
    if client and hasattr(client, 'get_ctx_size'):
        try:
            ctx_size = client.get_ctx_size() or 0
            if ctx_size > 0:
                # 1 token ~= 4 chars. Allow up to 25% of context window for a single tool output.
                dynamic_limit = int((ctx_size * 0.25) * 4)
                # Cap at 50,000 chars to prevent a single tool from consuming the entire budget
                return min(max(dynamic_limit, 8000), 50000)
        except Exception:
            pass
    return 12000

_MAX_TOOL_RESULT_CHARS = 12000

# Harness-internal bookkeeping files that are never user-facing artefacts.
# They live under <workspace>/.lollms_code/ and are managed by the agent
# runtime (scratchpad, task plan, user profile, turn checkpoint). They must
# never be streamed to the UI as an artefact card, nor produce patch notices.
_INTERNAL_ARTEFACT_NAMES = frozenset({
    "scratchpad.md",
    "current.md",
    "user.md",
    "turn_checkpoint.json",
})
_INTERNAL_ARTEFACT_DIR = ".lollms/lollms_code"


def is_internal_artefact_title(title: Optional[str]) -> bool:
    """True when `title` designates a harness-internal file (scratchpad, plan, …).

    Accepts plain names ("scratchpad.md"), workspace-relative paths
    (".lollms_code/scratchpad.md") or Windows-style paths.
    """
    if not title or not isinstance(title, str):
        return False
    norm = title.replace("\\", "/").strip().lstrip("./")
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if _INTERNAL_ARTEFACT_DIR in parts:
        return True
    return parts[-1].lower() in _INTERNAL_ARTEFACT_NAMES


def _repair_llm_tool_json(raw_text: str) -> str:
    """
    Repairs LLM-emitted tool-call JSON that strict json.loads rejects.

    Failure modes handled (state machine, in-string only):
    1. Raw control characters (\\n, \\r, \\t) inside string values.
    2. Unescaped inner double quotes, e.g. {"q": "INSERT { :x rdfs:label "Name"@en . }"}.
       A quote terminates the string ONLY when followed by a structural token
       (',' '}' ']' ':'); otherwise it is escaped as \\".
    3. Trailing truncation: missing closing braces/brackets are appended.

    Structural whitespace outside strings is never modified.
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

def _is_large_base64(v: str) -> bool:
    sample = v.replace("\n", "").replace("\r", "").replace(" ", "")
    if len(sample) < 500:
        return False
    return bool(_BASE64_RE.match(sample[:1000]))

def _sanitize_tool_result(tool_res: Any, max_chars: Optional[int] = None, client: Optional[Any] = None) -> str:
    if max_chars is None:
        max_chars = _calculate_dynamic_tool_char_limit(client)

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
            if _is_large_base64(obj):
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

        # Comprehensive Failure Detection
        # An "error" string alone does not indicate failure unless success is explicitly False
        # or a non-zero return code is present. Some tools return informational messages in "error".
        is_fail = (
            tool_res.get("success") is False
            or (inner_dict and inner_dict.get("success") is False)
            or tool_res.get("status_code", 200) not in (200, 201)
            or (inner_dict and inner_dict.get("status_code", 200) not in (200, 201))
            or (tool_res.get("return_code") is not None and tool_res.get("return_code") != 0)
            or (inner_dict and inner_dict.get("return_code") is not None and inner_dict.get("return_code") != 0)
            or (
                bool(tool_res.get("error"))
                and (
                    tool_res.get("success") is False
                    or (tool_res.get("return_code") is not None and tool_res.get("return_code") != 0)
                    or (tool_res.get("status_code", 200) not in (200, 201))
                )
            )
            or (
                inner_dict
                and bool(inner_dict.get("error"))
                and (
                    inner_dict.get("success") is False
                    or (inner_dict.get("return_code") is not None and inner_dict.get("return_code") != 0)
                    or (inner_dict.get("status_code", 200) not in (200, 201))
                )
            )
        )

        if is_fail:
            error_parts = ["⚠️ **Tool Execution Failed**"]

            error_msg = tool_res.get("error") or (inner_dict.get("error") if inner_dict else None)

            if not error_msg:
                raw_output = tool_res.get("output")
                if isinstance(raw_output, str) and raw_output.strip():
                    error_msg = raw_output.strip()
                elif isinstance(raw_output, dict) and raw_output.get("error"):
                    error_msg = raw_output["error"]

            if not error_msg:
                raw_keys = list(tool_res.keys()) if isinstance(tool_res, dict) else type(tool_res).__name__
                raw_preview = ""
                if isinstance(tool_res, dict):
                    preview_parts = []
                    for k, v in tool_res.items():
                        if k not in ("error", "traceback"):
                            val_str = str(v)[:300] if v is not None else "None"
                            preview_parts.append(f"  {k}: {val_str}")
                    if preview_parts:
                        raw_preview = "\nRaw content:\n" + "\n".join(preview_parts)
                error_msg = (
                    f"Tool execution failed (success=False) but the tool did not provide a descriptive error message. "
                    f"Raw keys: {raw_keys}.{raw_preview}"
                )
            error_parts.append(f"**Error Details:**\n{error_msg}")

            stderr = tool_res.get("stderr") or (inner_dict.get("stderr") if inner_dict else None)
            if stderr and str(stderr).strip():
                error_parts.append(f"**Standard Error (stderr):**\n```\n{str(stderr).strip()}\n```")

            out_val = tool_res.get("output")
            if isinstance(out_val, dict):
                inner_stdout = out_val.get("output") or out_val.get("stdout")
                if inner_stdout and str(inner_stdout).strip() and str(inner_stdout).strip() != str(error_msg).strip():
                    error_parts.append(f"**Output before failure:**\n{str(inner_stdout).strip()}")
            elif out_val and str(out_val).strip() and str(out_val).strip() != str(error_msg).strip():
                error_parts.append(f"**Output before failure:**\n{str(out_val).strip()}")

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
            return "⚠️ Tool returned success=True but NO output content was extracted. This likely means the document is image-based (scanned PDF), encrypted, or the extraction returned empty text. Try a different approach: use <unlock_file> to load the file natively, or use tool_grep_document to search for specific keywords."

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
        return "⚠️ Tool returned success=True but NO output content was extracted. This likely means the document is image-based (scanned PDF), encrypted, or the extraction returned empty text. Try a different approach: use <unlock_file> to load the file natively, or use tool_grep_document to search for specific keywords."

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

_STREAM_REPETITION_MIN_BLOCK_CHARS = 120
_STREAM_REPETITION_MIN_REPEATS = 3


def _collapse_stream_repetition(text: str, final: bool = False) -> str:
    """Collapse adjacent repeated line-blocks in *streamed* assistant text.

    Detects the classic small-model "echo loop": the same paragraph (2–4
    consecutive non-empty lines, or the same long single line) emitted 3+ times
    back to back. This can happen *inside one stream*, which the round-level
    `_texts_are_repetitive` guard never sees.

    Rules:
      * Blocks must be > ``_STREAM_REPETITION_MIN_BLOCK_CHARS`` chars total
        (short repeated words like "yes yes yes" are left alone).
      * At least ``_STREAM_REPETITION_MIN_REPEATS`` consecutive identical
        blocks are required before collapsing.
      * Only ADJACENT (back-to-back) repeats are collapsed; distinct lines
        further apart are untouched.
      * In non-final mode the trailing block is kept as-is so we can wait for
        the next chunk to determine whether it repeats.

    Returns the collapsed text. On non-final calls the input is only modified
    when a *completed* run of repeats is detected (>= min block chars).
    """
    if not text or len(text) < _STREAM_REPETITION_MIN_BLOCK_CHARS * 2:
        return text

    try:
        lines = text.split("\n")
    except Exception:
        return text

    if len(lines) < 4:
        return text

    changed = False
    output: List[str] = []
    i = 0
    n = len(lines)

    # Try block sizes from largest to smallest so we collapse whole paragraphs
    # rather than single lines of a paragraph.
    for block_size in (4, 3, 2, 1):
        if block_size > (n // _STREAM_REPETITION_MIN_REPEATS):
            continue
        i = 0
        new_lines: List[str] = []
        while i < n:
            # Gather up to block_size non-empty lines as candidate block.
            if not lines[i].strip():
                new_lines.append(lines[i])
                i += 1
                continue
            end = i
            non_empty_seen = 0
            while end < n and non_empty_seen < block_size:
                if lines[end].strip():
                    non_empty_seen += 1
                end += 1
            if non_empty_seen < block_size:
                new_lines.extend(lines[i:])
                i = n
                break
            candidate = lines[i:end]
            candidate_txt = "\n".join(candidate)
            if len(candidate_txt.strip()) < _STREAM_REPETITION_MIN_BLOCK_CHARS:
                new_lines.extend(candidate)
                i = end
                continue
            # Count consecutive repeats.
            repeats = 1
            probe = end
            while probe < n:
                probe_end = probe
                pe_seen = 0
                while probe_end < n and pe_seen < block_size:
                    if lines[probe_end].strip():
                        pe_seen += 1
                    probe_end += 1
                if pe_seen < block_size:
                    break
                if lines[probe:probe_end] == candidate:
                    repeats += 1
                    probe = probe_end
                else:
                    break
            if repeats >= _STREAM_REPETITION_MIN_REPEATS:
                # Non-final mode: if the run reaches the very end, defer — the
                # next chunk might extend it or diverge.
                if not final and probe >= n and block_size > 1:
                    new_lines.extend(candidate)
                    i = end
                    continue
                new_lines.extend(candidate)
                changed = True
                i = probe
            else:
                new_lines.extend(candidate)
                i = end
        lines = new_lines
        n = len(lines)

    if not changed:
        return text
    try:
        return "\n".join(lines)
    except Exception:
        return text


def _detect_structural_symbols(buffer: str, language: Optional[str] = None, art_type: str = "code") -> List[Dict[str, Any]]:
    if not buffer:
        return []

    # Only detect symbols on fully completed lines to prevent streaming prefix spam
    if "\n" not in buffer:
        return []
    completed_buffer = buffer[:buffer.rfind("\n")]
    lines = completed_buffer.splitlines()
    symbols: List[Dict[str, Any]] = []
    lang = (language or "").lower()
    in_py_class: Optional[str] = None

    for idx, line in enumerate(lines):
        line_str = line.strip()
        if not line_str:
            continue
        line_num = idx + 1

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

        if lang in ("javascript", "js", "typescript", "ts", "jsx", "tsx"):
            m_ts = re.match(r'^(?:export\s+)?(interface|type|enum)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_ts:
                kind = m_ts.group(1)
                name = m_ts.group(2)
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

    return symbols


def _extract_artefact_meta(buffer: str, language: Optional[str] = None, art_type: str = "code") -> Dict[str, Any]:
    """
    Extracts rich structural metadata from an artifact buffer without embedding the full raw content.
    """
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

    sections: List[Dict[str, Any]] = []
    current_section: Optional[str] = None
    lang = (language or "").lower()

    for idx, line in enumerate(lines):
        line_str = line.strip()
        if not line_str:
            continue

        if lang in ("markdown", "md") or art_type in ("document", "note", "skill", "scratchpad", "presentation"):
            m = re.match(r'^(#{1,6})\s+(.+)$', line_str)
            if m:
                sec = {"type": "heading", "name": m.group(2).strip(), "level": len(m.group(1)), "line": idx + 1}
                sections.append(sec)
                current_section = f"Section: {sec['name']}"
                continue

        if lang == "python" or art_type in ("code", "tool"):
            m = re.match(r'^(?:async\s+)?(def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m:
                sec = {"type": m.group(1), "name": m.group(2), "line": idx + 1}
                sections.append(sec)
                current_section = f"{m.group(1)} {m.group(2)}"
                continue

        if lang in ("javascript", "js", "typescript", "ts"):
            m = re.match(r'^(?:export\s+)?(?:async\s+)?(class|function|const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m:
                sec = {"type": m.group(1), "name": m.group(2), "line": idx + 1}
                sections.append(sec)
                current_section = f"{m.group(1)} {m.group(2)}"
                continue

        if lang == "html":
            m = re.match(r'<(section|div|nav|footer|header|main|article|form|table)\s+[^>]*(?:id|class)=["\']([^"\']*)["\']', line_str, re.IGNORECASE)
            if m:
                sec = {"type": "element", "name": f"<{m.group(1)} class='{m.group(2)}'>", "line": idx + 1}
                sections.append(sec)
                current_section = sec['name']
                continue
        elif lang == "css":
            m = re.match(r'^\s*([.#][a-zA-Z_][a-zA-Z0-9_-]*)\s*\{', line_str)
            if m:
                sec = {"type": "selector", "name": m.group(1), "line": idx + 1}
                sections.append(sec)
                current_section = sec['name']
                continue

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

class _ToolsManager:
    SYSTEM_TOOLS_DIR = Path("app/tools")
    USER_TOOLS_DIR = Path.home() / ".lollms_hub" / "tools"

    def __init__(self, extra_dirs: Optional[List[Union[str, Path]]] = None):
        self._extra_dirs: List[Path] = [Path(d) for d in (extra_dirs or [])]
        self._loaded_modules: Dict[str, ModuleType] = {}

    def list_available_files(self) -> List[Path]:
        files: set = set()
        for directory in [self.SYSTEM_TOOLS_DIR, self.USER_TOOLS_DIR] + self._extra_dirs:
            if directory.exists():
                for fp in directory.glob("*.py"):
                    if fp.name != "__init__.py":
                        files.add(fp.resolve())
        return sorted(files, key=lambda p: p.name.lower())

    def load_file(self, file_path: Union[str, Path]) -> ModuleType:
        fp = Path(file_path).resolve()
        key = str(fp)
        if key in self._loaded_modules:
            return self._loaded_modules[key]
        content = fp.read_text(encoding="utf-8")
        module_name = f"lollms_tools_{fp.stem}_{uuid.uuid4().hex[:8]}"
        module = ModuleType(module_name)
        module.__file__ = str(fp)
        exec(compile(content, str(fp), "exec"), module.__dict__)
        self._loaded_modules[key] = module
        return module

    def build_inline_tools_dict(self, sources: List[Union[str, Path, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
        tools_dict: Dict[str, Dict[str, Any]] = {}
        for src in sources:
            if isinstance(src, dict):
                name = src.get("name", "unknown")
                tools_dict[name] = src
                continue
            fp = Path(src)
            if not fp.exists():
                continue
            module = self.load_file(fp)
            callables = {name: getattr(module, name) for name in dir(module) if name.startswith("tool_") and callable(getattr(module, name))}
            for tool_name, fn in callables.items():
                doc = (fn.__doc__ or "").strip()
                params: List[Dict[str, Any]] = []
                arg_pattern = re.compile(r'^\s*-\s+([\w_]+)\s*\(([\w_]+)(?:,\s*optional)?\):\s*(.*)', re.MULTILINE | re.IGNORECASE)
                for m in arg_pattern.finditer(doc):
                    pname, ptype, pdesc = m.groups()
                    is_optional = "optional" in m.group(0).lower()
                    p_entry: Dict[str, Any] = {"name": pname, "type": ptype.lower(), "description": pdesc.strip()}
                    if is_optional:
                        p_entry["optional"] = True
                    params.append(p_entry)
                tools_dict[tool_name] = {"name": tool_name, "callable": fn, "parameters": params, "description": doc.split('\n\n')[0].strip() if doc else f"Execute {tool_name}"}
        return tools_dict


class _AgentStreamState:
    def __init__(self, callback: Optional[Callable] = None, event_mode: Any = None, workspace_path: Optional[Path] = None):
        try:
            from lollms_client.lollms_types import normalize_event_mode, EventMode
            self.event_mode = normalize_event_mode(event_mode) if event_mode is not None else EventMode.PROCESSING_TAG_MODE
        except Exception:
            self.event_mode = event_mode or 0
        self._event_mode = self.event_mode
        self.callback = callback
        self.workspace_path: Optional[Path] = Path(workspace_path).resolve() if workspace_path else None

        self.content = ""
        self.completed_actions: List[Dict[str, Any]] = []

        self._is_accumulating_tool = False
        self._is_accumulating_artifact = False

        self._is_accumulating_context = False
        self._context_tag_name = ""

        self._tool_buffer = ""
        self._pending_buffer = ""
        self._raw_stream_buffer = ""

        self._in_code_fence = False
        self._code_fence_buffer = ""
        self._code_fence_hold_buffer = ""
        self._in_inline_code = False

        self._in_think_block = False
        self._think_buffer = ""

        self.context_trigger = False
        self.artifact_trigger = False
        self.tool_trigger = False
        self.tool_json_data = ""
        self._action_dispatched: bool = False
        self.next_reasoning_effort: Optional[str] = None
        self.live_artifact_meta: Optional[Dict[str, Any]] = None
        self._done_intercepted: bool = False
        self._seen_symbol_keys: set = set()
        self._is_internal_artifact: bool = False

    @property
    def is_tag_mode(self) -> bool:
        if hasattr(self.event_mode, "has_tags"):
            return self.event_mode.has_tags
        val = getattr(self.event_mode, "value", self.event_mode)
        return val in (0, 2)

    @property
    def is_callback_mode(self) -> bool:
        if hasattr(self.event_mode, "has_callbacks"):
            return self.event_mode.has_callbacks
        val = getattr(self.event_mode, "value", self.event_mode)
        return val in (1, 2)

    def _cb(self, text: str, msg_type=None, meta: Optional[Dict] = None):
        if self.callback is None:
            return
        try:
            mt = msg_type if msg_type is not None else MSG_TYPE.MSG_TYPE_CHUNK

            # Gating based on EventMode doctrine:
            if self.event_mode == EventMode.SILENT_MODE:
                if mt != MSG_TYPE.MSG_TYPE_CHUNK:
                    return
                # Only clean normal chunks are emitted in SILENT_MODE
                self.callback(text, mt, meta or {})
                return

            if self.event_mode == EventMode.PROCESSING_TAG_MODE:
                # In PROCESSING_TAG_MODE, ONLY MSG_TYPE_CHUNK is emitted
                if mt != MSG_TYPE.MSG_TYPE_CHUNK:
                    return
                self.callback(text, mt, meta or {})
                return

            if self.event_mode == EventMode.FULL_CALLBACK_MODE:
                # In FULL_CALLBACK_MODE: emit dedicated events, but ensure chunks have no processing tags
                self.callback(text, mt, meta or {})
                return

            # MIXED_MODE: both
            self.callback(text, mt, meta or {})
        except Exception:
            pass

    def _check_exact_control_tag_match(self, buffer: str) -> int:
        if not buffer:
            return -1

        lines = buffer.splitlines(keepends=True)
        if not lines:
            return -1

        last_line = lines[-1].strip()
        if not last_line:
            return -1

        for tag in ["<done/>", "<done>", "</done>", "<end/>", "<end>", "</end>"]:
            if last_line.lower() == tag:
                return len(buffer) - len(last_line)

        for tag in ["<tool>", "<artifact>", "<artefact>", "<refactor_history>"]:
            if last_line.lower() == tag:
                return len(buffer) - len(last_line)

        for tag in ["</tool>", "</artifact>", "</artefact>", "</refactor_history>", "</processing>"]:
            if last_line.lower() == tag:
                return len(buffer) - len(last_line)

        return -1

    def feed(self, chunk: str) -> bool:
        if not isinstance(chunk, str) or not chunk:
            return True

        # Strip model template artifacts ([TOOL_CALLS] and leaked skill boundary lines)
        if "[TOOL_CALLS]" in chunk or "[TOOL_CALLS" in chunk or "TOOL_CALLS]" in chunk or "=== END ACTIVE SKILLS ===" in chunk:
            chunk = re.sub(r'\[TOOL_CALLS\][^\n]*\n?', '', chunk, flags=re.IGNORECASE)
            chunk = re.sub(r'\[TOOL_CALLS[^\n]*\n?', '', chunk, flags=re.IGNORECASE)
            chunk = re.sub(r'=== END (?:ACTIVE )?SKILLS ===\s*', '', chunk, flags=re.IGNORECASE)
            if not chunk:
                return True

        self._raw_stream_buffer += chunk
        self._pending_buffer += chunk

        if "<think>" in self._pending_buffer and not self._in_think_block:
            idx = self._pending_buffer.find("<think>")
            text_before = self._pending_buffer[:idx]
            if text_before:
                self.content += text_before
                self._cb(text_before)
            self._pending_buffer = self._pending_buffer[idx + 7:]
            self._in_think_block = True
            self._think_buffer = ""
            if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                self._cb("<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
            elif self.event_mode == EventMode.MIXED_MODE:
                self._cb("<think>\n", MSG_TYPE.MSG_TYPE_CHUNK)

        if self._in_think_block:
            close_idx = self._pending_buffer.find("</think>")
            if close_idx != -1:
                thought_chunk = self._pending_buffer[:close_idx]
                clean_chunk = re.sub(r'</?think>\n?', '', thought_chunk, flags=re.IGNORECASE)
                self._think_buffer += clean_chunk
                if clean_chunk:
                    if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                    elif self.event_mode == EventMode.MIXED_MODE:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                    elif self.event_mode.has_thought_events:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                if self.event_mode.has_thought_tags:
                    self._cb("\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
                self._pending_buffer = self._pending_buffer[close_idx + 8:]
                self._in_think_block = False
            else:
                thought_chunk = self._pending_buffer
                clean_chunk = re.sub(r'</?think>\n?', '', thought_chunk, flags=re.IGNORECASE)
                self._think_buffer += clean_chunk
                self._pending_buffer = ""
                if clean_chunk:
                    if self.event_mode.has_thought_tags and not self.event_mode.has_thought_events:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                    elif self.event_mode == EventMode.MIXED_MODE:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_CHUNK)
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                    elif self.event_mode.has_thought_events:
                        self._cb(clean_chunk, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                return True

        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact and not self._in_code_fence and not self._in_inline_code:
            done_match = re.search(r'</*\s*(?:done|end)\s*/?\s*>', self._pending_buffer, re.IGNORECASE)
            if done_match:
                text_before = self._pending_buffer[:done_match.start()].strip()
                if text_before:
                    self.content += text_before
                    self._cb(text_before)

                self._pending_buffer = ""
                self._done_intercepted = True
                self._cb("", MSG_TYPE.MSG_TYPE_INFO, {"done_intercepted": True})
                return False

        if self._done_intercepted and (self._is_accumulating_artifact or self._is_accumulating_tool):
            if self._is_accumulating_artifact:
                self._tool_buffer += self._pending_buffer
                self._pending_buffer = ""
                self._try_complete_artifact()
            elif self._is_accumulating_tool:
                self._tool_buffer += self._pending_buffer
                self._pending_buffer = ""
                self._try_complete_tool()
            return True

        # ── ⚡ DYNAMIC EFFORT INTERCEPTION (<effort level="..."/>) ──
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact and not self._in_code_fence and not self._in_inline_code:
            effort_match = re.search(r'(?m)^\s*(?!`)(?!.*\|)<effort\b([^>]*)(?:/>|>.*?</effort>)', self._pending_buffer, re.IGNORECASE | re.DOTALL)
            if effort_match:
                tag_start_idx = effort_match.start()
                tag_full = effort_match.group(0)
                attrs_part = effort_match.group(1)

                lvl_match = re.search(r'(?:level|value)=["\']([^"\']+)["\']', attrs_part, re.IGNORECASE)
                effort_level = lvl_match.group(1).lower().strip() if lvl_match else "medium"
                self.next_reasoning_effort = effort_level
                ASCIIColors.info(f"[AgentStreamState] Intercepted <effort> tag: level='{effort_level}'.")

                text_before = self._pending_buffer[:tag_start_idx]
                if text_before:
                    self.content += text_before
                    self._cb(text_before)

                self._pending_buffer = self._pending_buffer[tag_start_idx + len(tag_full):]

                if self.is_tag_mode:
                    self._cb(f'\n<!-- effort:{effort_level} -->\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                if self.is_callback_mode:
                    self._cb("", MSG_TYPE.MSG_TYPE_INFO, {"type": "effort_change", "level": effort_level})
                return True

        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact and not self._in_code_fence and not self._in_inline_code:
            proc_match = re.search(r'(?m)^\s*<processing', self._pending_buffer, re.IGNORECASE)
            if proc_match:
                self._pending_buffer = re.sub(r'(?m)^\s*<processing[^>]*>', '', self._pending_buffer, flags=re.IGNORECASE)
                return False

        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            context_match = re.search(r'(?m)^\s*(?:```(?:xml|bash|json)?\s*)?<(unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder|scratchpad_append|scratchpad_patch|scratchpad_clear|user_profile_update|user_profile_clear|mem_new|mem_update|mem_load|mem_delete|mem_search|mem_tag|generate_image|edit_image)\b', self._pending_buffer, re.IGNORECASE)
            if context_match:
                tag_name = context_match.group(1).lower()
                tag_start_idx = self._pending_buffer.find(f"<{context_match.group(1)}")
                if tag_start_idx == -1:
                    tag_start_idx = context_match.start()

                text_before = self._pending_buffer[:context_match.start()]
                if text_before:
                    self.content += text_before
                    self._cb(text_before)

                self._is_accumulating_context = True
                self.context_trigger = True
                self._context_tag_name = tag_name
                self._tool_buffer = self._pending_buffer[tag_start_idx:]
                self._pending_buffer = ""
                self._in_code_fence = False
                self._code_fence_hold_buffer = ""

                if self.is_tag_mode:
                    self._cb(f'\n<processing type="context" title="{tag_name}">\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                self._try_complete_context_tag()
                return True

        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            if "```" in self._pending_buffer:
                self._code_fence_buffer += self._pending_buffer
                self._pending_buffer = ""

                while "```" in self._code_fence_buffer:
                    idx = self._code_fence_buffer.find("```")
                    before = self._code_fence_buffer[:idx]
                    self._code_fence_buffer = self._code_fence_buffer[idx + 3:]

                    if not self._in_code_fence:
                        self._in_code_fence = True
                        self.content += before + "```"
                        self._cb(before + "```")
                    else:
                        self._in_code_fence = False
                        if self._code_fence_hold_buffer:
                            self.content += self._code_fence_hold_buffer
                            self._cb(self._code_fence_hold_buffer)
                            self._code_fence_hold_buffer = ""
                        if before:
                            self.content += before
                            self._cb(before)
                        self.content += "```"
                        self._cb("```")

                if self._in_code_fence:
                    self._code_fence_hold_buffer += self._code_fence_buffer
                    self._code_fence_buffer = ""
                    return True
                else:
                    self._pending_buffer = self._code_fence_buffer
                    self._code_fence_buffer = ""
            elif self._in_code_fence:
                self._code_fence_hold_buffer += self._pending_buffer
                self._pending_buffer = ""
                return True

        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact and not self._in_code_fence:
            if "`" in self._pending_buffer:
                if self._in_inline_code:
                    idx = self._pending_buffer.find("`")
                    if idx != -1:
                        self._in_inline_code = False
                        inline_content = self._pending_buffer[:idx]
                        self.content += inline_content + "`"
                        self._cb(inline_content + "`")
                        self._pending_buffer = self._pending_buffer[idx + 1:]
                    else:
                        self.content += self._pending_buffer
                        self._cb(self._pending_buffer)
                        self._pending_buffer = ""
                        return True
                else:
                    idx = self._pending_buffer.find("`")
                    before = self._pending_buffer[:idx]
                    remainder = self._pending_buffer[idx + 1:]
                    closing_idx = remainder.find("`")
                    if closing_idx != -1:
                        inline_content = remainder[:closing_idx]
                        self.content += before + "`" + inline_content + "`"
                        self._cb(before + "`" + inline_content + "`")
                        self._pending_buffer = remainder[closing_idx + 1:]
                    else:
                        self._in_inline_code = True
                        self.content += before + "`"
                        self._cb(before + "`")
                        self._pending_buffer = remainder
                        return True
            elif self._in_inline_code:
                idx = self._pending_buffer.find("`")
                if idx != -1:
                    self._in_inline_code = False
                    inline_content = self._pending_buffer[:idx]
                    self.content += inline_content + "`"
                    self._cb(inline_content + "`")
                    self._pending_buffer = self._pending_buffer[idx + 1:]
                else:
                    self.content += self._pending_buffer
                    self._cb(self._pending_buffer)
                    self._pending_buffer = ""
                    return True

        if self._is_accumulating_tool:
            self._tool_buffer += self._pending_buffer
            if self._event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                self._cb(self._pending_buffer, MSG_TYPE.MSG_TYPE_CHUNK, {"live_tool_chunk": True})
            self._pending_buffer = ""
            self._try_complete_tool()
            return True

        if self._is_accumulating_artifact:
            incoming_chunk = self._pending_buffer
            self._tool_buffer += incoming_chunk
            self._pending_buffer = ""

            art_lang = self.live_artifact_meta.get("language", "") if self.live_artifact_meta else ""
            art_type = self.live_artifact_meta.get("art_type", "code") if self.live_artifact_meta else "code"
            art_title = self.live_artifact_meta.get("title", "artifact") if self.live_artifact_meta else "artifact"

            # ── 🚧 SANITIZE STREAMED PEEK: never expose the closing tag or trailing
            #    scaffolding (</artifact>, <done/>, fences) to the live preview. Only the
            #    body portion of this chunk may reach the UI; _try_complete_artifact()
            #    parses the full buffer (incl. close tag) downstream.
            close_match = re.search(r'</art(?:ifact|efact)>', self._tool_buffer, re.IGNORECASE)
            if close_match:
                body_upto_close = self._tool_buffer[:close_match.start()]
                # Emit only the newly-arrived portion that precedes the close tag.
                already_streamed = len(self._tool_buffer) - len(incoming_chunk)
                emit_end = len(body_upto_close) - already_streamed
                streamable_chunk = incoming_chunk[:emit_end] if emit_end > 0 else ""
            else:
                streamable_chunk = incoming_chunk

            # Harness-internal files (scratchpad, plan, …) are never streamed
            # to the UI: no artefact card, no patch notice, no live chunks.
            self._is_internal_artifact = is_internal_artefact_title(art_title)

            # ── 🔄 DYNAMIC PATCH DETECTION IN STREAM BUFFER ──
            if (
                self.live_artifact_meta
                and not self.live_artifact_meta.get("is_patch")
                and not self._is_internal_artifact
            ):
                if (
                    "<<<<<<< SEARCH" in self._tool_buffer
                    or bool(re.search(r'^\s*<{5,10}\s*SEARCH\b', self._tool_buffer, re.MULTILINE | re.IGNORECASE))
                ):
                    self.live_artifact_meta["is_patch"] = True
                    self.live_artifact_meta["operation"] = "patch"
                    if self._event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        self._cb("", getattr(MSG_TYPE, "MSG_TYPE_ARTEFACT_BUILD_START", MSG_TYPE.MSG_TYPE_CHUNK), {
                            **self.live_artifact_meta,
                            "stream_complete": False
                        })
                    if self._event_mode in (EventMode.PROCESSING_TAG_MODE, EventMode.MIXED_MODE):
                        # Signal patch mode via metadata only — never emit visible text
                        # into the streamed block (would corrupt the rendered diff).
                        self._cb("", MSG_TYPE.MSG_TYPE_CHUNK, {
                            "was_processed": True,
                            "event_type": "artifact_mode_switch",
                            "artifact_title": art_title,
                            "is_patch": True,
                            "operation": "patch"
                        })

            # Stream whole generated content directly into content container
            # (only the sanitized body portion — never the closing tag/scaffolding)
            # Internal harness files must never leak into the visible message text.
            if streamable_chunk and not self._is_internal_artifact:
                self.content += streamable_chunk

            # Parse structural symbols in active buffer
            symbols = _detect_structural_symbols(self._tool_buffer, art_lang, art_type)
            new_symbols = []
            for sym in symbols:
                sym_key = f"{sym['symbol_type']}::{sym['symbol_name']}::{sym['line']}"
                if sym_key not in self._seen_symbol_keys:
                    self._seen_symbol_keys.add(sym_key)
                    new_symbols.append(sym)

            if new_symbols and not self._is_internal_artifact:
                for sym in new_symbols:
                    if self._event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                        self._cb("", getattr(MSG_TYPE, "MSG_TYPE_ARTEFACT_SYMBOL_DETECTED", MSG_TYPE.MSG_TYPE_CHUNK), {
                            "title": art_title,
                            "art_type": art_type,
                            "language": art_lang,
                            "symbol": sym,
                            "symbol_type": sym.get("symbol_type"),
                            "symbol_name": sym.get("symbol_name"),
                            "line": sym.get("line"),
                            "detail": sym.get("detail"),
                            "signature": sym.get("signature"),
                        })

                    if self._event_mode == EventMode.PROCESSING_TAG_MODE or self._event_mode == EventMode.MIXED_MODE:
                        status_msg = f"  • {sym['detail']} (line {sym['line']})\n"
                        self._cb(status_msg, MSG_TYPE.MSG_TYPE_CHUNK, {
                            "was_processed": True,
                            "event_type": "symbol_detected",
                            "symbol": sym,
                            "artifact_title": art_title
                        })

            if streamable_chunk and not self._is_internal_artifact:
                if self._event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    self._cb(streamable_chunk, MSG_TYPE.MSG_TYPE_CHUNK, {
                        "live_artifact_chunk": True,
                        "artifact_title": art_title,
                        "artifact_lang": art_lang,
                        "is_patch": self.live_artifact_meta.get("is_patch", False) if self.live_artifact_meta else False,
                        "operation": self.live_artifact_meta.get("operation", "full_rewrite") if self.live_artifact_meta else "full_rewrite"
                    })
                elif self._event_mode == EventMode.PROCESSING_TAG_MODE:
                    self._cb(streamable_chunk, MSG_TYPE.MSG_TYPE_CHUNK, {
                        "was_processed": True, 
                        "event_type": "artifact_chunk",
                        "artifact_title": art_title,
                        "is_patch": self.live_artifact_meta.get("is_patch", False) if self.live_artifact_meta else False,
                        "operation": self.live_artifact_meta.get("operation", "full_rewrite") if self.live_artifact_meta else "full_rewrite",
                        "live_artifact_chunk": True
                    })

            self._try_complete_artifact()

            if self._is_accumulating_artifact and len(self._tool_buffer) > 500:
                attrs_match = re.search(r'<art(?:ifact|efact)[^>]*>', self._tool_buffer, re.IGNORECASE)
                if attrs_match:
                    attrs_str = attrs_match.group(0)
                    new_title = self.live_artifact_meta.get("title", "artifact") if self.live_artifact_meta else "artifact"
                    new_lang = self.live_artifact_meta.get("language", "") if self.live_artifact_meta else ""

                    updated = False
                    for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                        if m.group(1).lower() in ("name", "title") and m.group(2) != new_title:
                            new_title = m.group(2)
                            updated = True
                        elif m.group(1).lower() == "language" and m.group(2) != new_lang:
                            new_lang = m.group(2)
                            updated = True

                    if updated and self.live_artifact_meta:
                        self.live_artifact_meta["title"] = new_title
                        self.live_artifact_meta["language"] = new_lang
                        self._is_internal_artifact = is_internal_artefact_title(new_title)
                        if not self._is_internal_artifact:
                            try:
                                self._cb("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, self.live_artifact_meta)
                            except Exception:
                                pass
            return True

        if self._is_accumulating_context:
            self._tool_buffer += self._pending_buffer
            self._pending_buffer = ""
            self._try_complete_context_tag()
            return True

        # Intercept bare/blockquoted tool JSON calls: >{"name": "tool_..."} or `>{"name": "tool_..."}
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            bare_tool_json_match = re.search(
                r'(?m)^\s*(?:[-=]{3,}\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(?:```(?:json)?\s*)?\{"name":\s*"(tool_\w+)"',
                self._pending_buffer,
                re.IGNORECASE
            )
            if bare_tool_json_match:
                tag_start_idx = bare_tool_json_match.start()
                text_before = self._pending_buffer[:tag_start_idx]
                text_before = re.sub(r'(?m)^\s*(?:[-=]{3,}|`{1,3}|>|`>|>`|\}|`\})\s*$', '', text_before)
                text_before = re.sub(r'[`>\s]+$', '', text_before)
                if text_before.strip():
                    self.content += text_before
                    self._cb(text_before)

                candidate_buffer = self._pending_buffer[tag_start_idx:]
                balanced_json = self._extract_balanced_json(candidate_buffer)
                if balanced_json:
                    try:
                        parsed_call = json.loads(balanced_json)
                        tool_nm = parsed_call.get("name", bare_tool_json_match.group(1))
                        tool_prms = parsed_call.get("parameters", {})
                        norm_json = json.dumps({"name": tool_nm, "parameters": tool_prms})

                        self.completed_actions.append({"type": "tool", "json": norm_json})
                        self.tool_json_data = norm_json
                        self.tool_trigger = True
                        self._action_dispatched = True

                        end_offset = candidate_buffer.find(balanced_json) + len(balanced_json)
                        trailing_tail = candidate_buffer[end_offset:]
                        tail_clean = re.sub(r'^\s*(?:</tool>|`{1,3}|\}|`\}|[-=]{3,})\s*', '', trailing_tail, flags=re.IGNORECASE)
                        self._pending_buffer = tail_clean

                        if self.is_callback_mode:
                            self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {"tool_name": tool_nm, "parameters": tool_prms, "stream_complete": True})
                        return True
                    except Exception:
                        pass

        # Intercept curly-brace pseudo-tags: ```{tool}{name='...', parameters={...}} or {artifact}{name='...'}
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            pseudo_tool_match = re.search(
                r'(?m)^\s*(?:```)?\{tool\}\s*(?:\{|\(|\[)?name=[\'"]([^\'"]+)[\'"](?:,\s*parameters=(\{.*?\}))?',
                self._pending_buffer,
                re.DOTALL | re.IGNORECASE
            )
            if pseudo_tool_match:
                tag_start_idx = pseudo_tool_match.start()
                text_before = self._pending_buffer[:tag_start_idx]
                if text_before.strip():
                    self.content += text_before
                    self._cb(text_before)

                tool_nm = pseudo_tool_match.group(1).strip()
                raw_params = pseudo_tool_match.group(2)
                tool_prms = {}
                if raw_params:
                    try:
                        tool_prms = json.loads(raw_params.replace("'", '"'))
                    except Exception:
                        pass

                norm_json = json.dumps({"name": tool_nm, "parameters": tool_prms})
                self.completed_actions.append({"type": "tool", "json": norm_json})
                self.tool_json_data = norm_json
                self.tool_trigger = True
                self._action_dispatched = True

                self._pending_buffer = self._pending_buffer[pseudo_tool_match.end():]
                self._pending_buffer = re.sub(r'^\s*\}*\s*(?:```)?\n?', '', self._pending_buffer)
                if self.is_callback_mode:
                    self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {"tool_name": tool_nm, "parameters": tool_prms, "stream_complete": True})
                return True

            pseudo_art_match = re.search(
                r'(?m)^\s*(?:```)?\{artifact\}\s*\{name=[\'"]([^\'"]+)[\'"](?:,\s*type=[\'"]([^\'"]+)[\'"])?\}?\s*(?:```)?\s*\n?(.*?)(?=(?:```)?\{artifact\}|(?:```)?\{tool\}|\Z)',
                self._pending_buffer,
                re.DOTALL | re.IGNORECASE
            )
            if pseudo_art_match and pseudo_art_match.group(3).strip():
                tag_start_idx = pseudo_art_match.start()
                text_before = self._pending_buffer[:tag_start_idx]
                if text_before.strip():
                    self.content += text_before
                    self._cb(text_before)

                art_name = pseudo_art_match.group(1).strip()
                art_type = pseudo_art_match.group(2) or "code"
                art_body = pseudo_art_match.group(3).strip()
                synthesized_xml = f'<artifact name="{art_name}" type="{art_type}">\n{art_body}\n</artifact>'

                self.completed_actions.append({"type": "artifact", "xml": synthesized_xml})
                self.artifact_trigger = True
                self._action_dispatched = True

                self._pending_buffer = self._pending_buffer[pseudo_art_match.end():]
                return True

        # Intercept bare function-call syntax: tool_<name>(arg=val, ...)
        # Small models frequently emit `tool_read_file(file_name="readme.md")` as a
        # bare line WITHOUT any <tool> wrapper or JSON payload. Convert it into a
        # proper <tool>{...}</tool> block so the standard pipeline handles it.
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            bare_fn_match = re.search(
                r'(?m)^[ \t]*(?:```(?:python|xml|json)?\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(tool_\w+)\s*\((.*?)\)\s*$',
                self._pending_buffer,
                re.DOTALL | re.IGNORECASE
            )
            if bare_fn_match:
                _raw_fn = bare_fn_match.group(1)
                _raw_args = bare_fn_match.group(2)

                # Refuse to hijack a line that is actually inside an active call
                # form that is already complete (e.g. `<tool>tool_x(...)</tool>`)
                # by only accepting forms that do NOT already have a <tool> prefix
                # in the same line.
                line_prefix = self._pending_buffer[:bare_fn_match.start()].rsplit("\n", 1)[-1]
                if "<tool" not in line_prefix.lower():
                    _parsed_args: Dict[str, Any] = {}
                    _arg_pattern = re.compile(
                        r'([a-zA-Z_]\w*)\s*=\s*(?:'
                        r'"((?:[^"\\]|\\.)*)"'
                        r"|'((?:[^'\\]|\\.)*)'"
                        r'|(true|false|null|None|True|False)'
                        r'|(-?\d+(?:\.\d+)?)'
                        r'|([^,\)]+)'
                        r')',
                        re.IGNORECASE
                    )
                    for _am in _arg_pattern.finditer(_raw_args):
                        _akey = _am.group(1)
                        if _am.group(2) is not None:
                            _aval: Any = _am.group(2)
                        elif _am.group(3) is not None:
                            _aval = _am.group(3)
                        elif _am.group(4) is not None:
                            _tok = _am.group(4).lower()
                            _aval = {"true": True, "false": False, "none": None, "null": None}.get(_tok, _am.group(4))
                        elif _am.group(5) is not None:
                            _num = _am.group(5)
                            try:
                                _aval = int(_num) if "." not in _num else float(_num)
                            except ValueError:
                                _aval = _num
                        else:
                            _aval = str(_am.group(6) or "").strip()

                        # Normalise path-like keys to `file_name` and safe relatives.
                        if _akey.lower() in ("path", "file_path", "filepath", "filename"):
                            _akey = "file_name"
                        _parsed_args[_akey] = _aval

                    _normalized = json.dumps({"name": _raw_fn, "parameters": _parsed_args})
                    self.completed_actions.append({"type": "tool", "json": _normalized})
                    self.tool_json_data = _normalized
                    self.tool_trigger = True
                    self._action_dispatched = True

                    # Drop any conversational preamble already streamed on the same
                    # line, and clear the matched call from the pending buffer.
                    _before = self._pending_buffer[:bare_fn_match.start()]
                    if _before.strip():
                        self.content += _before
                        self._cb(_before)

                    self._pending_buffer = self._pending_buffer[bare_fn_match.end():]

                    ASCIIColors.info(
                        f"[AgentStreamState] Normalized bare function call '{_raw_fn}(...)' → JSON tool call."
                    )
                    if self.is_callback_mode:
                        self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {
                            "tool_name": _raw_fn,
                            "parameters": _parsed_args,
                            "stream_complete": True
                        })
                    return True

        # Intercept bare brace-call syntax: tool_<name>{arg: val, ...}
        # Small models (gemma-2B, etc.) frequently emit `tool_generate_image{prompt: "..."}`
        # as a bare line WITHOUT <tool> wrapper and WITHOUT parens around args. Convert
        # it into a proper tool call so downstream parsing succeeds.
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            bare_brace_match = re.search(
                r'(?m)^[ \t]*(?:```(?:python|xml|json)?\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(tool_\w+)\s*\{(.*?)\}\s*$',
                self._pending_buffer,
                re.DOTALL | re.IGNORECASE
            )
            if bare_brace_match:
                _brace_fn = bare_brace_match.group(1)
                _brace_args = bare_brace_match.group(2)

                line_prefix = self._pending_buffer[:bare_brace_match.start()].rsplit("\n", 1)[-1]
                if "<tool" not in line_prefix.lower():
                    _parsed_args: Dict[str, Any] = {}
                    # Tolerant key:value scanner — allows UNQUOTED keys (JS-style,
                    # which gemma emits) and quoted/unquoted values. Delimiter is
                    # a comma OUTSIDE any quoted string.
                    _kv_re = re.compile(
                        r'([a-zA-Z_]\w*)\s*:\s*(?:'
                        r'"((?:[^"\\]|\\.)*)"'
                        r"|'((?:[^'\\]|\\.)*)'"
                        r'|(true|false|null|None|True|False)'
                        r'|(-?\d+(?:\.\d+)?)'
                        r'|([^,}]+)'
                        r')',
                        re.IGNORECASE
                    )
                    for _am in _kv_re.finditer(_brace_args):
                        _akey = _am.group(1)
                        if _am.group(2) is not None:
                            _aval: Any = _am.group(2)
                        elif _am.group(3) is not None:
                            _aval = _am.group(3)
                        elif _am.group(4) is not None:
                            _tok = _am.group(4).lower()
                            _aval = {"true": True, "false": False, "none": None, "null": None}.get(_tok, _am.group(4))
                        elif _am.group(5) is not None:
                            _num = _am.group(5)
                            try:
                                _aval = int(_num) if "." not in _num else float(_num)
                            except ValueError:
                                _aval = _num
                        else:
                            _aval = str(_am.group(6) or "").strip()
                        if _akey.lower() in ("path", "file_path", "filepath", "filename"):
                            _akey = "file_name"
                        _parsed_args[_akey] = _aval

                    _normalized = json.dumps({"name": _brace_fn, "parameters": _parsed_args})
                    self.completed_actions.append({"type": "tool", "json": _normalized})
                    self.tool_json_data = _normalized
                    self.tool_trigger = True
                    self._action_dispatched = True

                    _before = self._pending_buffer[:bare_brace_match.start()]
                    if _before.strip():
                        self.content += _before
                        self._cb(_before)

                    self._pending_buffer = self._pending_buffer[bare_brace_match.end():]

                    ASCIIColors.info(
                        f"[AgentStreamState] Normalized bare brace call '{_brace_fn}{{...}}' → JSON tool call."
                    )
                    if self.is_callback_mode:
                        self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {
                            "tool_name": _brace_fn,
                            "parameters": _parsed_args,
                            "stream_complete": True
                        })
                    return True

        # Intercept direct XML tool calls (e.g. <tool_load_skill title="..." /> or `><tool_...>)
        if not self._in_think_block and not self._is_accumulating_tool and not self._is_accumulating_artifact:
            direct_tool_match = re.search(r'(?m)^\s*(?:[-=]{3,}\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(?:```(?:xml|json)?\s*)?<(tool_\w+)\b([^>]*?)(?:>(.*?)</\1>|/?>)', self._pending_buffer, re.DOTALL | re.IGNORECASE)
            if direct_tool_match:
                tool_name = direct_tool_match.group(1)
                attrs_str = direct_tool_match.group(2) or ""
                body_str = (direct_tool_match.group(3) or "").strip()

                params = {}
                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                    params[m.group(1)] = m.group(2)
                if body_str and not params:
                    params["title"] = body_str

                normalized_json = json.dumps({"name": tool_name, "parameters": params})
                self.completed_actions.append({"type": "tool", "json": normalized_json})
                self.tool_json_data = normalized_json
                self.tool_trigger = True
                self._action_dispatched = True

                text_before = self._pending_buffer[:direct_tool_match.start()]
                text_before = re.sub(r'[`>\s]+$', '', text_before)
                if text_before.strip():
                    self.content += text_before
                    self._cb(text_before)

                self._pending_buffer = self._pending_buffer[direct_tool_match.end():]
                self._in_code_fence = False
                self._code_fence_hold_buffer = ""

                if self.is_callback_mode:
                    self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {"tool_name": tool_name, "parameters": params, "stream_complete": True})
                return True

            tool_match = re.search(r'(?m)^\s*(?:[-=]{3,}\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(?:```(?:xml|json)?\s*)?<\s*tool(?:\s+name=["\'][^"\']*["\'])?\s*>', self._pending_buffer, re.IGNORECASE)
            if tool_match:
                tag_start_idx = self._pending_buffer.lower().find("<tool")
                if tag_start_idx == -1:
                    tag_start_idx = tool_match.start()

                text_before = self._pending_buffer[:tool_match.start()]
                text_before = re.sub(r'[`>\s]+$', '', text_before)
                if text_before:
                    stripped_before = text_before.strip()
                    if stripped_before:
                        self.content += text_before
                        self._cb(text_before)

                self._is_accumulating_tool = True
                self.tool_trigger = True
                self._tool_buffer = self._pending_buffer[tag_start_idx:]
                self._pending_buffer = ""
                self._in_code_fence = False
                self._code_fence_hold_buffer = ""

                if self.is_callback_mode:
                    self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {"tool_name": "pending", "parameters": {}})

                if self.is_tag_mode:
                    self._cb('\n<processing type="tool" title="pending">\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                self._try_complete_tool()
                return True

            artifact_match = re.search(r'(?m)^\s*(?:[-=]{3,}\s*)?(?:`{1,3}\s*)?(?:>\s*)?(?:`{1,3}\s*)?(?:```(?:xml)?\s*)?<\s*art(?:ifact|efact)\b', self._pending_buffer, re.IGNORECASE)
            if artifact_match:
                tag_start_idx = self._pending_buffer.find("<art")
                if tag_start_idx == -1:
                    tag_start_idx = artifact_match.start()

                partial_tag_buffer = self._pending_buffer[tag_start_idx:]

                full_tag_match = re.search(r'<art(?:ifact|efact)[^>]*>', partial_tag_buffer, re.IGNORECASE)
                if not full_tag_match:
                    text_before = self._pending_buffer[:artifact_match.start()]
                    text_before = re.sub(r'[`>\s]+$', '', text_before)
                    if text_before:
                        self.content += text_before
                        self._cb(text_before)
                    self._pending_buffer = partial_tag_buffer
                    return True

                text_before = self._pending_buffer[:artifact_match.start()]
                text_before = re.sub(r'[`>\s]+$', '', text_before)
                if text_before:
                    self.content += text_before
                    self._cb(text_before)

                self._is_accumulating_artifact = True
                self.artifact_trigger = True
                self._tool_buffer = partial_tag_buffer
                self._pending_buffer = ""
                self._in_code_fence = False
                self._code_fence_hold_buffer = ""
                self._seen_symbol_keys.clear()

                attrs_str = full_tag_match.group(0)
                title = "artifact"
                lang = "python"
                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                    if m.group(1).lower() in ("name", "title"):
                        title = m.group(2)
                    elif m.group(1).lower() == "language":
                        lang = m.group(2)

                parsed_art_type = "code"
                type_match = re.search(r'type=["\']([^"\']*)["\']', self._tool_buffer, re.IGNORECASE)
                if type_match:
                    parsed_art_type = type_match.group(1)

                parsed_operation = None
                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                    if m.group(1).lower() == "operation":
                        parsed_operation = m.group(2).lower()

                is_patch_start = (
                    parsed_operation == "patch"
                    or "<<<<<<< SEARCH" in partial_tag_buffer
                    or bool(re.search(r'^\s*<{5,10}\s*SEARCH\b', partial_tag_buffer, re.MULTILINE | re.IGNORECASE))
                )
                operation_type = "patch" if is_patch_start else (parsed_operation or "full_rewrite")

                self.live_artifact_meta = {
                    "title": title,
                    "art_type": parsed_art_type,
                    "language": lang,
                    "is_patch": is_patch_start,
                    "operation": operation_type
                }
                self._is_internal_artifact = is_internal_artefact_title(title)

                if self._event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                    try:
                        if not self._is_internal_artifact:
                            self._cb("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                "title": title,
                                "art_type": parsed_art_type,
                                "language": lang,
                                "is_patch": is_patch_start,
                                "operation": operation_type,
                                "stream_complete": False,
                                "line_count": 0,
                                "size_chars": 0,
                                "current_section": None,
                                "sections": []
                            })
                            # Immediately emit any initial body content arriving with the opening tag
                            initial_body = partial_tag_buffer[full_tag_match.end():]
                            if initial_body:
                                self._cb(initial_body, MSG_TYPE.MSG_TYPE_CHUNK, {
                                    "live_artifact_chunk": True,
                                    "artifact_title": title,
                                    "artifact_lang": lang
                                })
                    except Exception:
                        pass

                if self._event_mode == EventMode.PROCESSING_TAG_MODE and not self._is_internal_artifact:
                    op_icon = "🔧" if operation_type == "patch" else "✍️"
                    op_label = "Patching" if operation_type == "patch" else "Writing"
                    start_status = f'\n{op_icon} {op_label} {parsed_art_type} artifact: {title} (operation: {operation_type})...\n'

                    self._cb(start_status, MSG_TYPE.MSG_TYPE_CHUNK, {
                        "was_processed": True,
                        "event_type": "artifact_start",
                        "artifact_title": title,
                        "art_type": parsed_art_type,
                        "is_patch": is_patch_start,
                        "operation": operation_type
                    })

                self._try_complete_artifact()
                return True

            refactor_match = re.search(r'(?m)^\s*(?!`)(?!.*\|)<refactor_history\b', self._pending_buffer, re.IGNORECASE)
            if refactor_match:
                tag_start_idx = refactor_match.start()
                text_before = self._pending_buffer[:tag_start_idx]
                if text_before:
                    self.content += text_before
                    self._cb(text_before)

                self._is_accumulating_context = True
                self._context_tag_name = "refactor_history"
                self._tool_buffer = self._pending_buffer[tag_start_idx:]
                self._pending_buffer = ""

                if self.is_callback_mode:
                    self._cb("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": "refactor_history", "files": [], "status": "streaming"})

                if self.is_tag_mode:
                    self._cb(f'\n<processing type="context" title="refactor_history">\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                self._try_complete_context_tag()
                return True

        def _ends_with_partial_tag(buffer: str) -> int:
            tags_to_check = [
                "<tool", "<tool_name", "<done", "<artifact", "<artefact", "<unlock_file", "<lock_file",
                "<hide_file", "<refactor_history", "<collapse_folder", "<uncollapse_folder",
                "<scratchpad_append", "<scratchpad_patch", "<scratchpad_clear",
                "<user_profile_update", "<user_profile_clear", "<mem_new", "<mem_update", "<think"
            ]

            def _is_at_line_start(buf: str, idx: int) -> bool:
                if idx == 0:
                    return True
                j = idx - 1
                while j >= 0 and buf[j] != '\n':
                    if not buf[j].isspace():
                        return False
                    j -= 1
                return True

            for tag in tags_to_check:
                for i in range(1, len(tag)):
                    if buffer.endswith(tag[:i]):
                        start_idx = len(buffer) - i
                        if _is_at_line_start(buffer, start_idx):
                            return start_idx

            # Fallback: Check for unclosed tags with attributes (e.g. '<artifact name="...')
            for tag in tags_to_check:
                idx = buffer.rfind(tag)
                if idx != -1 and ">" not in buffer[idx:]:
                    if _is_at_line_start(buffer, idx):
                        return idx

            return -1

        exact_match_idx = self._check_exact_control_tag_match(self._pending_buffer)
        if exact_match_idx != -1:
            partial_idx = -1
        else:
            partial_idx = _ends_with_partial_tag(self._pending_buffer)

        if partial_idx != -1:
            text_before = self._pending_buffer[:partial_idx]
            if text_before:
                text_before = _collapse_stream_repetition(text_before)
                self.content += text_before
                self._cb(text_before)
            self._pending_buffer = self._pending_buffer[partial_idx:]
            return True

        clean_chunk = _collapse_stream_repetition(self._pending_buffer)
        self.content += clean_chunk
        self._cb(clean_chunk)
        self._pending_buffer = ""
        return True


    @staticmethod
    def _extract_balanced_json(text: str) -> Optional[str]:
        start_idx = text.find('{')
        if start_idx == -1:
            return None

        depth = 0
        in_string = False
        escape = False
        string_char = ""

        for i in range(start_idx, len(text)):
            char = text[i]

            if in_string:
                if char == '\\':
                    escape = not escape
                elif char == string_char and not escape:
                    in_string = False
                else:
                    escape = False
                continue

            if char in ('"', "'"):
                in_string = True
                string_char = char
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return text[start_idx:i + 1]

        return None

    def _parse_xml_tool_block(self, content_between_tags: str) -> Optional[Dict[str, Any]]:
        """Parse a tool call body with the CENTRAL lollms tool system.

        Delegates to :func:`lollms_client.lollms_tool_system.parse_tool_call_block`
        so the streaming interceptor speaks the same pure-XML grammar as the rest
        of the client (canonical ``<param>value</param>`` children), while the
        legacy ``<tool_name name="…"/>`` / ``<parameters>{json}</parameters>``
        shapes stay tolerated for small models that drift. Returns ``None`` when
        no call at all could be recovered.
        """
        try:
            from lollms_client.lollms_tool_system import parse_tool_call_block
            return parse_tool_call_block(content_between_tags)
        except Exception:
            return None

    def _try_complete_tool(self) -> None:
        close_match = re.search(r'</tool>\s*', self._tool_buffer, re.IGNORECASE)
        if not close_match:
            return

        end_idx = close_match.start()
        end_len = len(close_match.group(0))

        full_tool_call = self._tool_buffer[:end_idx + end_len]

        open_tag_match = re.search(r'<tool\b([^>]*)>', full_tool_call, re.IGNORECASE)
        tool_tag_attrs = open_tag_match.group(1) if open_tag_match else ""
        if open_tag_match:
            content_between_tags = full_tool_call[open_tag_match.end():end_idx]
        else:
            content_between_tags = full_tool_call[:end_idx]

        self._is_accumulating_tool = False
        remaining = self._tool_buffer[end_idx + end_len:]
        self._tool_buffer = ""
        self._code_fence_hold_buffer = ""

        # ── 🩹 LOOSE SIBLING PARAMETER RECOVERY ──
        # Small models frequently emit a bodyless `<tool name="…"></tool>` and
        # then place the actual parameter tags as BARE SIBLINGS right after it:
        #
        #   <tool name="tool_write_file"></tool>
        #   <file_name>src/ui.rs</file_name>
        #   <content>...payload...</content>
        #
        # Parsing only the block's interior yields zero params, so the LCP
        # required-parameter guard reports "You supplied: <none>" — AND the sibling
        # tags were previously forwarded to the user as raw prose (the "leak"
        # seen in the acrobat_clone session).
        #
        # Fix: when the block body is empty AND the tail begins with `<name>…`
        # tags whose names are NOT well-known control tags, fold them into the
        # tool call (so parse_tool_call_block binds them) and remove them from
        # `remaining` so they never reach the stream as text.
        if not content_between_tags.strip() and remaining:
            _CONTROL_TAG_PREFIXES = (
                "tool", "artifact", "artefact", "done", "end", "processing",
                "think", "refactor_history", "unlock_file", "lock_file",
                "hide_file", "pin_file", "unpin_file", "collapse_folder",
                "uncollapse_folder", "scratchpad_append", "scratchpad_patch",
                "scratchpad_clear", "user_profile_update", "user_profile_clear",
                "mem_new", "mem_update", "mem_load", "mem_delete", "mem_search",
                "mem_tag", "generate_image", "edit_image", "effort",
                "sub-agent", "delegate", "agent", "report",
            )
            # Scan leading `<name>…</name>` sibling tags (allowing whitespace
            # between) until we hit a control tag, prose, or the next opener.
            _sibling_re = re.compile(
                r'\s*<([A-Za-z_][A-Za-z0-9_-]*)\b[^>]*>(.*?)</\1\s*>',
                re.DOTALL,
            )
            _cursor = 0
            _sibling_chunks = []
            while _cursor < len(remaining):
                _m = _sibling_re.match(remaining, _cursor)
                if not _m:
                    break
                _tag_lc = _m.group(1).lower()
                if _tag_lc in _CONTROL_TAG_PREFIXES or any(
                    _tag_lc.startswith(p) for p in _CONTROL_TAG_PREFIXES
                ):
                    break
                _sibling_chunks.append(_m.group(0))
                _cursor = _m.end()
            if _sibling_chunks:
                _sibling_text = "".join(_sibling_chunks)
                # Fold the sibling block into the tool body so the central parser
                # (`parse_tool_call_block`) binds each `<param>` child natively.
                full_tool_call = (
                    full_tool_call[:end_idx + end_len]
                    + _sibling_text
                )
                content_between_tags = (
                    (content_between_tags or "") + _sibling_text
                )
                remaining = remaining[_cursor:]
                ASCIIColors.info(
                    f"[AgentStreamState] Recovered {len(_sibling_chunks)} loose "
                    f"sibling parameter(s) emitted outside `</tool>` for "
                    f"'{tool_tag_attrs.strip() or 'tool'}'; folding into the call."
                )

        if remaining:
            self._pending_buffer = remaining

        raw_data = None
        resolved_tool_name = "malformed_tool_call"
        resolved_params = {}

        # Check for attributes on <tool name="..." parameters="..."> itself
        attr_tool_name = None
        attr_params = {}
        if tool_tag_attrs:
            # Quote-safe extraction: the value may be a call expression with
            # inner quotes (`tool_show_workspace_tree(folder='')`).
            name_m = re.search(
                r'\bname\s*=\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\')',
                tool_tag_attrs, re.IGNORECASE,
            )
            if name_m:
                attr_tool_name = (name_m.group(1) or name_m.group(2) or "").strip()
            param_m = re.search(r'parameters=["\']([^"\']*)["\']', tool_tag_attrs, re.IGNORECASE)
            if param_m:
                raw_param_attr = param_m.group(1).strip()
                if "=" in raw_param_attr and not raw_param_attr.startswith("{"):
                    for kv in raw_param_attr.split(","):
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            attr_params[k.strip()] = v.strip().strip('"\'')
                else:
                    try:
                        attr_params = json.loads(raw_param_attr)
                    except Exception:
                        pass

        # The CENTRAL tool system parses the full block (opener + body): canonical
        # pure XML, legacy <tool_name/>/<parameters> shapes, and a bare-name body
        # (<tool>tool_list_files</tool>) all resolve here.
        try:
            from lollms_client.lollms_tool_system import parse_tool_call_block
            _central_call = parse_tool_call_block(full_tool_call)
        except Exception:
            _central_call = None

        if _central_call and _central_call.get("name"):
            resolved_tool_name = str(_central_call.get("name") or "").strip()
            resolved_params = _central_call.get("parameters") or {}
            if not isinstance(resolved_params, dict):
                resolved_params = {}
            raw_data = {"name": resolved_tool_name, "parameters": resolved_params}
        elif attr_tool_name:
            resolved_tool_name = attr_tool_name
            json_body = self._extract_balanced_json(content_between_tags)
            if json_body:
                try:
                    parsed_inner = json.loads(json_body)
                    if isinstance(parsed_inner, dict):
                        resolved_params = parsed_inner.get("parameters", parsed_inner)
                except Exception:
                    resolved_params = attr_params
            else:
                resolved_params = attr_params
            raw_data = {"name": resolved_tool_name, "parameters": resolved_params}
        else:
            _peeled_bare_call = False
            # ── 🩹 COMPOSITE NAME+BRACE BODY (e.g. `tool_generate_image{prompt: "..."`) ──
            # When the model puts a bare `tool_name{args}` inside `<tool>...</tool>`,
            # the body is neither canonical XML nor JSON. Peel the leading name
            # NOW (before balanced-JSON extraction) so the JSON chain below sees
            # just the `{...}` object with a proper attr_tool_name set.
            _composite = re.match(
                r'^\s*(tool_[a-zA-Z0-9_]+)\s*(\{.*\})\s*$',
                content_between_tags,
                re.DOTALL,
            )
            if _composite and not attr_tool_name:
                attr_tool_name = _composite.group(1)
                content_between_tags = _composite.group(2)

            # ── 🩹 COMPOSITE NAME+PAREN BODY (e.g. `tool_generate_image(prompt="..."`) ──
            # Same idea for a parenthesised call — INCLUDING a truncated one
            # (out-of-token-budget mid-args, no closing `)`). Parse name + args
            # with the tolerant `key=value` scanner and SKIP the JSON chain.
            _paren_call = re.match(
                r'^\s*(tool_[a-zA-Z0-9_]+)\s*\((.*?)(?:\)|\Z)\s*$',
                content_between_tags,
                re.DOTALL,
            )
            if _paren_call and not attr_tool_name:
                attr_tool_name = _paren_call.group(1)
                _args_str = _paren_call.group(2).strip()
                _parsed: Dict[str, Any] = {}
                if _args_str:
                    for _am in re.finditer(
                        r'([a-zA-Z_]\w*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|"([^"]*)\Z|\'([^\']*)\Z|([^,\)]+))',
                        _args_str,
                    ):
                        _ak = _am.group(1).strip()
                        if _am.group(2) is not None:
                            _av: Any = _am.group(2)
                        elif _am.group(3) is not None:
                            _av = _am.group(3)
                        elif _am.group(4) is not None:
                            _av = _am.group(4)
                        elif _am.group(5) is not None:
                            _av = _am.group(5)
                        else:
                            _av = (_am.group(6) or "").strip()
                        if _ak.lower() in ("path", "file_path", "filepath", "filename"):
                            _ak = "file_name"
                        _parsed[_ak] = _av
                resolved_tool_name = attr_tool_name
                resolved_params = _parsed
                raw_data = {"name": resolved_tool_name, "parameters": resolved_params}
                content_between_tags = ""  # JSON chain will be a no-op
                _peeled_bare_call = True

            if not _peeled_bare_call:
                json_body = self._extract_balanced_json(content_between_tags)
                if json_body is None:
                    json_body = content_between_tags.strip()
                    if not json_body:
                        json_body = "{}"

                def _fix_unescaped_backslashes(text: str) -> str:
                    valid_json_escapes = r'\\(["\\/bfnrtu])'
                    def replacer(m):
                        if m.group(1) in ('"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'):
                            return m.group(0)
                        return '\\\\' + m.group(1)
                    return re.sub(valid_json_escapes, replacer, text)

                sanitized_json_body = _fix_unescaped_backslashes(json_body)

                # ── 🩹 QUOTE UNQUOTED KEYS (JS-style `{key: "val"}` → `{"key": "val"}`) ──
                # Small models (gemma-2B, etc.) emit brace-block tool payloads with
                # unquoted keys: `{prompt: "a rabbit"}`. That is valid JavaScript but
                # NOT valid JSON nor a valid Python literal — both `json.loads` and
                # `ast.literal_eval` refuse it. Quote the bare keys first so the
                # standard parse chain succeeds.
                def _quote_unquoted_keys(text: str) -> str:
                    out = []
                    i = 0
                    n = len(text)
                    in_str: Optional[str] = None
                    while i < n:
                        c = text[i]
                        if in_str:
                            out.append(c)
                            if c == "\\" and i + 1 < n:
                                out.append(text[i + 1])
                                i += 2
                                continue
                            if c == in_str:
                                in_str = None
                            i += 1
                            continue
                        if c in ('"', "'"):
                            in_str = c
                            out.append(c)
                            i += 1
                            continue
                        # Check for `{` or `,` followed by optional ws, an identifier, ws, `:`
                        if c in ("{", ","):
                            out.append(c)
                            i += 1
                            ws = ""
                            while i < n and text[i].isspace():
                                ws += text[i]
                                i += 1
                            ident_start = i
                            while i < n and (text[i].isalnum() or text[i] == "_"):
                                i += 1
                            ident = text[ident_start:i]
                            # Skip trailing ws after the identifier to check for `:`
                            p = i
                            while p < n and text[p].isspace():
                                p += 1
                            if ident and p < n and text[p] == ":" and not ident[0].isdigit():
                                out.append(ws + '"' + ident + '"')
                                i = p
                            else:
                                out.append(ws + ident)
                            continue
                        out.append(c)
                        i += 1
                    return "".join(out)

                try:
                    sanitized_json_body = _quote_unquoted_keys(sanitized_json_body)
                except Exception:
                    pass

                # ── 🛠️ HYBRID TOLERANCE PARSER (JSON -> Python AST Literal -> Repair) ──
                raw_data = None
                try:
                    raw_data = json.loads(sanitized_json_body)
                except Exception:
                    pass

                if not isinstance(raw_data, dict):
                    try:
                        # Safely evaluates Python dict syntax with single quotes and True/False/None
                        parsed_ast = ast.literal_eval(sanitized_json_body)
                        if isinstance(parsed_ast, dict):
                            raw_data = parsed_ast
                            ASCIIColors.success("[AgentStreamState] Recovered tool call payload via Python literal evaluation.")
                    except Exception:
                        pass

                if not isinstance(raw_data, dict):
                    repaired = sanitized_json_body
                    while repaired.count('{') > repaired.count('}'):
                        repaired += '}'
                    while repaired.count('[') > repaired.count(']'):
                        repaired += ']'
                    try:
                        raw_data = json.loads(repaired)
                    except Exception:
                        try:
                            repaired_payload = _repair_llm_tool_json(sanitized_json_body)
                            raw_data = json.loads(repaired_payload)
                        except Exception:
                            raw_data = None

                if isinstance(raw_data, dict):
                    # Prefer a `name` inside the JSON; otherwise fall back to an
                    # `attr_tool_name` recovered earlier (composite `tool_x{...}`
                    # form peeled at the top of this branch).
                    resolved_tool_name = raw_data.get("name") or attr_tool_name or "malformed_tool_call"
                    if "parameters" in raw_data and isinstance(raw_data["parameters"], dict):
                        resolved_params = raw_data["parameters"]
                    else:
                        resolved_params = {k: v for k, v in raw_data.items() if k != "name"}
                else:
                    if attr_tool_name:
                        # JSON chain failed but a valid tool name was recovered
                        # (e.g. from the composite `tool_x{...}` form peeled earlier).
                        resolved_tool_name = attr_tool_name
                        resolved_params = {}
                    else:
                        resolved_tool_name = "malformed_tool_call"
                        resolved_params = {}
                        ASCIIColors.warning(f"[AgentStreamState] Failed to parse tool call payload: {sanitized_json_body[:200]}")

            # 🛠️ TOOL NAME NORMALIZATION (Extract tool_name from tool_name(args=...)) ──
            # Tolerate a TRUNCATED call (out-of-token-budget mid-args): `tool_x(prompt="...`
            # has no closing `)` / quote — still extract the name and salvage the args.
            if resolved_tool_name and "(" in resolved_tool_name:
                call_match = re.match(r'^\s*([a-zA-Z_]\w*)\s*\((.*?)(?:\)|\Z)\s*$', resolved_tool_name.strip(), re.DOTALL)
                if call_match:
                    clean_fn_name = call_match.group(1).strip()
                    inline_args_str = call_match.group(2).strip()
                    ASCIIColors.info(f"[AgentStreamState] Normalized function call name '{resolved_tool_name}' -> '{clean_fn_name}'.")
                    resolved_tool_name = clean_fn_name

                    if inline_args_str:
                        # Skip a trailing unterminated fragment cleanly: the regex
                        # captures to `\Z` so an unclosed quoted string yields the
                        # partial value up to the end (best-effort).
                        # Alternatives (in order): closed double-quote, closed single-quote,
                        # UNTERMINATED double / single (truncated call — capture to end),
                        # bare value. The unterminated branches also clean the value.
                        for arg_m in re.finditer(
                            r'([a-zA-Z_]\w*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|"([^"]*)\Z|\'([^\']*)\Z|([^,\)]+))',
                            inline_args_str,
                        ):
                            arg_k = arg_m.group(1).strip()
                            if arg_m.group(2) is not None:
                                arg_v = arg_m.group(2)
                            elif arg_m.group(3) is not None:
                                arg_v = arg_m.group(3)
                            elif arg_m.group(4) is not None:
                                arg_v = arg_m.group(4)
                            elif arg_m.group(5) is not None:
                                arg_v = arg_m.group(5)
                            else:
                                arg_v = (arg_m.group(6) or "").strip()
                            if arg_k not in resolved_params:
                                if arg_v.lower() == "true":
                                    resolved_params[arg_k] = True
                                elif arg_v.lower() == "false":
                                    resolved_params[arg_k] = False
                                else:
                                    try:
                                        resolved_params[arg_k] = int(arg_v)
                                    except ValueError:
                                        try:
                                            resolved_params[arg_k] = float(arg_v)
                                        except ValueError:
                                            resolved_params[arg_k] = arg_v

        if self.is_callback_mode and resolved_tool_name != "malformed_tool_call":
            try:
                self._cb("", MSG_TYPE.MSG_TYPE_TOOL_START, {
                    "tool_name": resolved_tool_name,
                    "parameters": resolved_params,
                    "stream_complete": True
                })
            except Exception:
                pass

        if self.is_tag_mode:
            self._cb('\n</processing>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

        raw_data = {"name": resolved_tool_name, "parameters": resolved_params}

        normalized_json = json.dumps(raw_data)

        self.tool_json_data = normalized_json
        self.tool_trigger = True
        self._action_dispatched = True

        if resolved_tool_name == "malformed_tool_call":
            self.completed_actions.append({
                "type": "malformed_json",
                "raw_body": content_between_tags[:1000]
            })
        else:
            self.completed_actions.append({"type": "tool", "json": normalized_json})

    def _try_complete_artifact(self) -> None:
        close_match = re.search(r'</art(?:ifact|efact)>\s*', self._tool_buffer, re.IGNORECASE)
        if not close_match:
            return

        end_idx = close_match.start()
        end_len = len(close_match.group(0))

        full_artifact_call = self._tool_buffer[:end_idx + end_len]

        self._is_accumulating_artifact = False
        remaining = self._tool_buffer[end_idx + end_len:]
        self._tool_buffer = ""
        self._code_fence_hold_buffer = ""

        if remaining:
            self._pending_buffer = remaining + self._pending_buffer

        if self.live_artifact_meta:
            attrs_match = re.search(r'<art(?:ifact|efact)[^>]*>', full_artifact_call, re.IGNORECASE)
            if attrs_match:
                attrs_str = attrs_match.group(0)
                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                    if m.group(1).lower() in ("name", "title"):
                        self.live_artifact_meta["title"] = m.group(2)
                    elif m.group(1).lower() == "language":
                        self.live_artifact_meta["language"] = m.group(2)

        if self.live_artifact_meta:
            is_patch_stream = "<<<<<<< SEARCH" in full_artifact_call
            self.live_artifact_meta["is_patch"] = is_patch_stream
            self.live_artifact_meta["operation"] = "patch" if is_patch_stream else "full_rewrite"

            type_match_end = re.search(r'type=["\']([^"\']*)["\']', full_artifact_call, re.IGNORECASE)
            if type_match_end:
                self.live_artifact_meta["art_type"] = type_match_end.group(1)

        art_type_end = self.live_artifact_meta.get("art_type", "code") if self.live_artifact_meta else "code"
        title_end = self.live_artifact_meta.get("title", "artifact") if self.live_artifact_meta else "artifact"
        lang_end = self.live_artifact_meta.get("language", "") if self.live_artifact_meta else ""
        is_patch_end = self.live_artifact_meta.get("is_patch", False) if self.live_artifact_meta else False
        operation_end = self.live_artifact_meta.get("operation", "full_rewrite") if self.live_artifact_meta else "full_rewrite"

        content_match = re.search(r'<art(?:ifact|efact)[^>]*>(.*?)</art(?:ifact|efact)>', full_artifact_call, re.DOTALL | re.IGNORECASE)
        body_content = content_match.group(1).strip() if content_match else ""

        # Strip any artifact content that might have leaked into self.content
        if body_content and body_content in self.content:
            self.content = self.content.replace(body_content, "").strip()

        # ── 💾 IMMEDIATE DISK FLUSH: Save completed artifact to disk the millisecond </artifact> closes ──
        disk_saved = False
        if self.workspace_path and body_content and title_end:
            try:
                target_rel = title_end.replace("\\", "/").strip().lstrip("./")
                file_target = (self.workspace_path / target_rel).resolve()

                # Verify containment to prevent directory traversal
                if str(file_target).startswith(str(self.workspace_path)):
                    file_target.parent.mkdir(parents=True, exist_ok=True)

                    has_patch_markers = bool(
                        re.search(r'^\s*<{5,10}\s*SEARCH\b', body_content, re.MULTILINE | re.IGNORECASE)
                        or re.search(r'^\s*={5,10}\s*$', body_content, re.MULTILINE)
                    )
                    is_effective_patch = is_patch_end or has_patch_markers

                    if is_effective_patch:
                        if file_target.exists():
                            from lollms_client.lollms_artefact import ArtefactManager
                            orig_text = file_target.read_text(encoding="utf-8", errors="ignore")
                            patched_text = ArtefactManager.apply_aider_patch(orig_text, body_content)
                            file_target.write_text(patched_text, encoding="utf-8")
                            disk_saved = True
                            ASCIIColors.success(f"[AgentStreamState] 💾 Real-time patched '{title_end}' to disk.")
                        else:
                            ASCIIColors.error(f"[AgentStreamState] Cannot patch '{title_end}': file does not exist on disk. Refusing to write raw patch markers.")
                    elif operation_end == "append" and file_target.exists():
                        orig_text = file_target.read_text(encoding="utf-8", errors="ignore")
                        sep = "" if orig_text.endswith("\n") else "\n"
                        file_target.write_text(orig_text + sep + body_content + "\n", encoding="utf-8")
                        disk_saved = True
                        ASCIIColors.success(f"[AgentStreamState] 💾 Real-time appended to '{title_end}' on disk.")
                    else:
                        if not has_patch_markers:
                            file_target.write_text(body_content, encoding="utf-8")
                            disk_saved = True
                            ASCIIColors.success(f"[AgentStreamState] 💾 Real-time flushed '{title_end}' to disk ({len(body_content):,} chars).")
                        else:
                            ASCIIColors.error(f"[AgentStreamState] Blocked writing raw patch markers into '{title_end}'.")
            except Exception as disk_err:
                ASCIIColors.warning(f"[AgentStreamState] Real-time disk write failed for '{title_end}': {disk_err}")

        is_internal_end = is_internal_artefact_title(title_end)

        if self.is_tag_mode and not is_internal_end:
            self._cb('\n</processing>\n', MSG_TYPE.MSG_TYPE_CHUNK, {
                "was_processed": True,
                "event_type": "artifact_complete",
                "artifact_title": title_end,
                "art_type": art_type_end,
                "is_patch": is_patch_end,
                "operation": operation_end
            })

        if self.is_callback_mode and not is_internal_end:
            self._cb("", getattr(MSG_TYPE, "MSG_TYPE_ARTEFACT_BUILD_END", MSG_TYPE.MSG_TYPE_CHUNK), {
                "title": title_end,
                "art_type": art_type_end,
                "language": lang_end,
                "version": 1,
                "is_patch": is_patch_end,
                "operation": operation_end,
                "content": body_content,
                "line_count": len(body_content.splitlines()),
                "size_chars": len(body_content),
                "success": True,
                "stream_complete": True,
                "execution_phase": False,
                "disk_saved": disk_saved,
            })

        self.completed_actions.append({"type": "artifact", "xml": full_artifact_call, "disk_saved": disk_saved})

        if self.live_artifact_meta:
            self.live_artifact_meta = None

        self._code_fence_hold_buffer = ""
        
         

    def _try_complete_context_tag(self) -> None:
        # 1. Check for paired tag: <tag ...>...</tag>
        closing_tag = f"</{self._context_tag_name}>"
        close_match = re.search(re.escape(closing_tag) + r'\s*', self._tool_buffer, re.IGNORECASE)
        if close_match:
            end_idx = close_match.start()
            end_len = len(close_match.group(0))

            full_tag_call = self._tool_buffer[:end_idx + end_len]

            self._is_accumulating_context = False
            remaining = self._tool_buffer[end_idx + end_len:]
            self._tool_buffer = ""
            self._code_fence_hold_buffer = ""

            if remaining:
                self._pending_buffer = remaining

            if self.is_tag_mode:
                self._cb('\n</processing>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

            self.completed_actions.append({"type": "context", "tag_name": self._context_tag_name, "xml": full_tag_call})
            self._action_dispatched = True
            return

        # 2. Check for self-closing tag: <tag ... />
        self_closing_match = re.search(r'^<(' + re.escape(self._context_tag_name) + r')\b[^>]*/>\s*', self._tool_buffer, re.IGNORECASE | re.DOTALL)
        if self_closing_match:
            end_len = len(self_closing_match.group(0))
            full_tag_call = self._tool_buffer[:end_len].strip()

            self._is_accumulating_context = False
            remaining = self._tool_buffer[end_len:]
            self._tool_buffer = ""
            self._code_fence_hold_buffer = ""

            if remaining:
                self._pending_buffer = remaining

            if self.is_tag_mode:
                self._cb('\n</processing>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

            self.completed_actions.append({"type": "context", "tag_name": self._context_tag_name, "xml": full_tag_call})
            self._action_dispatched = True
            return
        
         
        
    def flush_remaining_buffer(self):
        if self._in_think_block:
            self._in_think_block = False
            self._think_buffer = ""
            self._pending_buffer = ""

        if self._in_code_fence:
            self._in_code_fence = False
            hold = self._code_fence_hold_buffer
            self._code_fence_hold_buffer = ""
            if hold:
                self.feed(hold)

        if self._is_accumulating_tool:
            self._tool_buffer += self._pending_buffer
            self._pending_buffer = ""
            if "</tool>" not in self._tool_buffer.lower():
                self._tool_buffer += "</tool>"
            self._try_complete_tool()
            if self._is_accumulating_tool:
                self._is_accumulating_tool = False
                if self.completed_actions and self.completed_actions[-1].get("type") == "malformed_json":
                    self.completed_actions.pop()
                    ASCIIColors.warning("[AgentStreamState] Discarded phantom tool call with unparseable JSON from premature stream end.")
            return

        if self._is_accumulating_artifact:
            self._tool_buffer += self._pending_buffer
            self._pending_buffer = ""
            self._try_complete_artifact()

            if self._is_accumulating_artifact:
                self._is_accumulating_artifact = False

                if "<artifact" in self._tool_buffer.lower() or "<artefact" in self._tool_buffer.lower():
                    content_match = re.search(r'<art(?:ifact|efact)[^>]*>(.*)', self._tool_buffer, re.DOTALL | re.IGNORECASE)
                    if content_match:
                        body_content = content_match.group(1).strip()
                    else:
                        body_content = self._tool_buffer

                    if body_content:
                        full_artifact_call = self._tool_buffer
                        if "</artifact" not in full_artifact_call.lower() and "</artefact" not in full_artifact_call.lower():
                            full_artifact_call += "\n</artifact>"

                        self.completed_actions.append({"type": "artifact", "xml": full_artifact_call, "was_truncated": True})
            return

        if self._is_accumulating_context:
            self._tool_buffer += self._pending_buffer
            self._pending_buffer = ""
            self._try_complete_context_tag()
            if self._is_accumulating_context:
                clean_tool_buf = self._tool_buffer.strip()
                if clean_tool_buf.startswith("<") and (clean_tool_buf.endswith("/>") or clean_tool_buf.endswith(">")):
                    self.completed_actions.append({"type": "context", "tag_name": self._context_tag_name, "xml": clean_tool_buf})
                    self._action_dispatched = True
                self._is_accumulating_context = False
            return

        # ── 🛑 POST-STREAM SWEEP FOR MISSED ACTIONS (OUTSIDE MARKDOWN CODE FENCES) ──
        # Mask code fences so tags inside documentation code blocks are never intercepted
        fenced_blocks = {}
        def _mask_fence(m):
            ph = f"__FENCE_BLOCK_{len(fenced_blocks)}__"
            fenced_blocks[ph] = m.group(0)
            return ph

        content_unfenced = re.sub(r'```[\s\S]*?```', _mask_fence, self.content)

        ctx_tag_pat = re.compile(r'<(unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder|scratchpad_append|scratchpad_patch|scratchpad_clear|user_profile_update|user_profile_clear|mem_new|mem_update|mem_load|mem_delete|mem_search|mem_tag)\b[^>]*>(.*?)</\1>', re.DOTALL | re.IGNORECASE)
        for m in ctx_tag_pat.finditer(content_unfenced):
            t_name = m.group(1).lower()
            tag_xml = m.group(0).strip()
            self.completed_actions.append({"type": "context", "tag_name": t_name, "xml": tag_xml})
            self._action_dispatched = True
            content_unfenced = content_unfenced.replace(m.group(0), "")
            ASCIIColors.info(f"[AgentStreamState] Post-stream sweep intercepted missed context tag: <{t_name}>.")

        art_tag_pat = re.compile(r'<art(?:ifact|efact)\b[^>]*>.*?</art(?:ifact|efact)>', re.DOTALL | re.IGNORECASE)
        for m in art_tag_pat.finditer(content_unfenced):
            art_xml = m.group(0).strip()
            self.completed_actions.append({"type": "artifact", "xml": art_xml})
            self._action_dispatched = True
            content_unfenced = content_unfenced.replace(m.group(0), "")
            ASCIIColors.info("[AgentStreamState] Post-stream sweep recovered missed artifact tag.")

        tool_tag_pat = re.compile(r'<tool\b[^>]*>.*?</tool>', re.DOTALL | re.IGNORECASE)
        for m in tool_tag_pat.finditer(content_unfenced):
            t_xml = m.group(0).strip()
            tag_open_m = re.search(r'<tool\b([^>]*)>', t_xml, re.IGNORECASE)
            t_name = ""
            if tag_open_m:
                _tag_attrs = tag_open_m.group(1) or ""
                # Quote-safe extractor (see _try_complete_tool) — recovers a
                # call-expression head like tool_x(folder='') intact.
                nm = re.search(
                    r'\bname\s*=\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\')',
                    _tag_attrs, re.IGNORECASE,
                )
                if nm:
                    t_name = (nm.group(1) or nm.group(2) or "").strip()
                    # Normalise a call-expression head into name + params here
                    # too (the sweep does not go through parse_tool_call).
                    try:
                        from lollms_client.lollms_tool_call_format import (
                            _normalize_call_expression_head,
                        )
                        t_name, head_params = _normalize_call_expression_head(t_name)
                    except Exception:
                        head_params = {}
                else:
                    head_params = {}
            else:
                head_params = {}
            inner_json = self._extract_balanced_json(t_xml)
            if inner_json:
                try:
                    pj = json.loads(inner_json)
                    t_name = pj.get("name") or t_name
                    params_dict = pj.get("parameters", pj)
                    self.completed_actions.append({"type": "tool", "json": json.dumps({"name": t_name, "parameters": params_dict})})
                    self._action_dispatched = True
                except Exception:
                    pass
            elif t_name:
                # No JSON body: emit the call with any params recovered from a
                # call-expression head (e.g. tool_x(folder='')).
                self.completed_actions.append({
                    "type": "tool",
                    "json": json.dumps({"name": t_name, "parameters": head_params or {}}),
                })
                self._action_dispatched = True
            content_unfenced = content_unfenced.replace(m.group(0), "")

        # Unmask code fences
        for ph, orig in fenced_blocks.items():
            content_unfenced = content_unfenced.replace(ph, orig)

        self.content = content_unfenced

        # Clean dangling code fence markers, pseudo-tags, and artifacts
        self.content = re.sub(r'(?s)(?:```)?\{tool\}[^\n]*.*?\}*(?:```)?', '', self.content)
        self.content = re.sub(r'(?s)(?:```)?\{artifact\}[^\n]*.*?\}*(?:```)?', '', self.content)
        self.content = re.sub(r'```(?:xml|bash|json)?\s*\n?\s*```', '', self.content).strip()

        # ── FLUSH THE HOLD-BACK BUFFER FIRST ───────────────────────────────
        # The stream parser holds the last fragment back until it can rule out
        # a partially-received functional tag. A trailing `<done/>`/`</end>` is
        # EXACTLY the fragment that lands there when the stream ends right after
        # it — so the pending buffer must be merged into `content` (and a
        # trailing termination tag recognised) BEFORE the post-stream sweep
        # below, which used to run on a `content` that did not contain it yet
        # and let the turn end with no termination signal at all.
        if self._pending_buffer:
            trailing_done = re.search(r'</*\s*(?:done|end)\s*/?\s*>\s*$', self._pending_buffer, flags=re.IGNORECASE)
            cleaned_buffer = re.sub(r'</*\s*(?:done|end)\s*/?\s*>', '', self._pending_buffer, flags=re.IGNORECASE).strip()
            if trailing_done and not self._done_intercepted:
                self._done_intercepted = True
                ASCIIColors.info("[AgentStreamState] Trailing <done/> or <end/> found in the pending buffer. Setting termination flag.")
                try:
                    self._cb("", MSG_TYPE.MSG_TYPE_INFO, {"done_intercepted": True})
                except Exception:
                    pass
            elif cleaned_buffer:
                self.content += cleaned_buffer
                self._cb(cleaned_buffer)
            self._pending_buffer = ""

        # ── 🛑 POST-STREAM <done/> / <end/> SWEEP (DEFENSE-IN-DEPTH) ──
        if not self._done_intercepted:
            done_pattern = re.compile(r'(?i)</*\s*(?:done|end)\s*/?\s*>')
            if done_pattern.search(self.content):
                ASCIIColors.info("[AgentStreamState] Post-stream sweep detected missed <done/> or <end/> tag. Setting termination flag.")
                self._done_intercepted = True
                self.content = done_pattern.sub('', self.content).strip()
                # Announce the termination the stream parser missed, so the UI /
                # CLI renders the completion marker instead of appearing to stop
                # silently without ever issuing an end tag.
                try:
                    self._cb("", MSG_TYPE.MSG_TYPE_INFO, {"done_intercepted": True})
                except Exception:
                    pass

        # ── 🧹 POST-STREAM INTRA-CONTENT REPETITION COLLAPSE ──
        # The LLM sometimes emits the SAME paragraph or line-block two or more
        # times *inside a single stream* (not across rounds). The round-level
        # `_texts_are_repetitive` guard only catches inter-round repetition.
        # Collapse repeated multi-line blocks here so the final answer text is
        # clean even when the model loops on its own output mid-generation.
        self.content = _collapse_stream_repetition(self.content, final=True)

    def was_done_detected(self) -> bool:
        return self._done_intercepted

    def was_action_dispatched(self) -> bool:
        return bool(self.completed_actions) or self._action_dispatched or self.tool_trigger or self.artifact_trigger or self.context_trigger

    def get_tool_call_json(self) -> Optional[str]:
        if self.completed_actions:
            for act in reversed(self.completed_actions):
                if act.get("type") == "tool":
                    return act.get("json")
        return self.tool_json_data or None

    def get_clean_text(self) -> str:
        cleaned = self.content
        cleaned = re.sub(r'\[TOOL_CALLS\][^\n]*\n?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\[TOOL_CALLS[^\n]*\n?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'=== END (?:ACTIVE )?SKILLS ===\s*', '', cleaned, flags=re.IGNORECASE)
        # Scrub pseudo-tags
        cleaned = re.sub(r'(?s)(?:```)?\{tool\}[^\n]*.*?\}*(?:```)?', '', cleaned)
        cleaned = re.sub(r'(?s)(?:```)?\{artifact\}[^\n]*.*?\}*(?:```)?', '', cleaned)

        # Mask inline code spans before scrubbing standalone tool tags
        inline_spans = {}
        def _mask_inline(m):
            ph = f"__INLINE_CODE_{len(inline_spans)}__"
            inline_spans[ph] = m.group(0)
            return ph

        cleaned = re.sub(r'`[^`]+`', _mask_inline, cleaned)

        # Scrub any residual raw tool JSON or orphan closing tags
        cleaned = re.sub(r'(?m)^\s*>?(?:```(?:json)?\s*)?\{"name":\s*"tool_\w+.*$', '', cleaned)
        cleaned = re.sub(r'(?s)>?\s*\{"name":\s*"tool_\w+".*?\}\s*(?:</tool>)?', '', cleaned)
        # Full XML-tag-per-tool blocks: <tool_NAME ...>body</tool_NAME>. Must run
        # BEFORE the generic <tool> scrub below, because `\b` does not match
        # between `tool` and `_` (underscore is a word char), so <tool_foo>
        # would otherwise survive and leak into the rendered message.
        cleaned = re.sub(r'(?is)<(tool_[a-z0-9_]+)\b[^>]*>.*?</\1\s*>', '', cleaned)
        cleaned = re.sub(r'</?tool\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
        # Orphan / self-closing <tool_NAME ...> or </tool_NAME> tags left behind
        # (e.g. malformed or truncated emissions) — strip the bare tags.
        cleaned = re.sub(r'</?tool_[a-z0-9_]+\b[^>]*/?>', '', cleaned, flags=re.IGNORECASE)
        # Scrub any artifact tags that may have leaked into content
        cleaned = re.sub(r'(?s)<art(?:ifact|efact)\b[^>]*>.*?</art(?:ifact|efact)>?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'</?art(?:ifact|efact)\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
        # Truncated closing artifact tag at END OF STREAM (e.g. `</artifact` with
        # no closing `>`). The full-block scrub above needs an opening tag (already
        # stripped by the streaming tracker) and the orphan scrub requires a `>` —
        # so a dangling `</artifact` fragment survives and leaks into the visible
        # message. Strip any such fragment that occupies a whole line / stream end.
        cleaned = re.sub(r'(?im)[ \t]*</?art(?:ifact|efact)\b[^>\n]*$', '', cleaned)

        # Remove stray delimiter lines (e.g. `}`, ` `}, `---`, ```, `>, `)
        cleaned = re.sub(r'(?m)^\s*[`>]{1,4}\s*$', '', cleaned)
        cleaned = re.sub(r'(?m)^\s*[`>\s]*\}\s*$', '', cleaned)
        cleaned = re.sub(r'(?m)^\s*[-=]{3,}\s*$', '', cleaned)
        cleaned = re.sub(r'```(?:python|bash|sh|json|xml)?\s*$', '', cleaned).strip()

        for ph, orig in inline_spans.items():
            cleaned = cleaned.replace(ph, orig)

        cleaned = re.sub(r'[`>]{1,4}\s*$', '', cleaned).strip()
        # Final defensive pass: collapse any intra-stream echo loop the
        # streaming-level guard may have missed (e.g. when the LLM emits a
        # 2-line block 10+ times in a NON-adjacent pattern that the incremental
        # detector deferred on).
        cleaned = _collapse_stream_repetition(cleaned, final=True)
        return cleaned.strip()
    
     
