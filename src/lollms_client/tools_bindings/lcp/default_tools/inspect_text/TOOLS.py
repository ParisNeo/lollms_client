"""
inspect_text.py
LCP toolset for targeted inspection of persisted text files in the sandboxed
workspace. Complements the tool-output windowing doctrine: when a large tool
output is offloaded to a .log file, the LLM uses these tools to read exactly
the region it needs instead of re-loading the whole payload.

Tools:
  - tool_read_lines:  1-based inclusive line window reader.
  - tool_read_chars:  character-offset window reader.
  - tool_grep_file:   regex search returning matches with surrounding
                      context lines (grep -C behavior).
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "Inspect Text"
TOOL_LIBRARY_DESC = "Targeted inspection of workspace text files: read a line range, a character-offset window, or grep with surrounding context. Designed for examining stripped tool outputs and large logs without reloading them entirely."
TOOL_LIBRARY_ICON = "🔍"

_DEFAULT_CONTEXT_LINES = 3
_MAX_CONTEXT_LINES = 50
_MAX_RETURN_CHARS = 20000
_HIDDEN_PART_RE = re.compile(r"(?:^|/)(?:\.versions|__pycache__|\.git)(?:/|$)", re.IGNORECASE)

# Bytes scanned when sniffing for binary content. A NUL byte or a high ratio
# of non-decodable bytes in this head window marks the file as binary.
_SNIFF_BYTES = 8192


# Each office/media format is parsed by a dedicated LCP toolset. The reader tool
# name MUST match the real callable in that toolset, and the flag names the
# capability that must be enabled for the toolset to be mounted in the session.
# Forwarding is only a *suggestion*: the target toolset may not be loaded, so the
# hint is phrased conditionally rather than as a hard instruction.
_BINARY_KIND_BY_EXT = {
    ".doc": ("Word document", "word_tools", "tool_read_word", "enable_word"),
    ".docx": ("Word document", "word_tools", "tool_read_word", "enable_word"),
    ".docm": ("Word document", "word_tools", "tool_read_word", "enable_word"),
    ".xls": ("Excel workbook", "excel_tools", "tool_read_excel", "enable_excel"),
    ".xlsx": ("Excel workbook", "excel_tools", "tool_read_excel", "enable_excel"),
    ".xlsm": ("Excel workbook", "excel_tools", "tool_read_excel", "enable_excel"),
    ".ods": ("Excel workbook", "excel_tools", "tool_read_excel", "enable_excel"),
    ".ppt": ("PowerPoint presentation", "powerpoint_tools", "tool_read_powerpoint", "enable_powerpoint"),
    ".pptx": ("PowerPoint presentation", "powerpoint_tools", "tool_read_powerpoint", "enable_powerpoint"),
    ".pptm": ("PowerPoint presentation", "powerpoint_tools", "tool_read_powerpoint", "enable_powerpoint"),
    ".odp": ("PowerPoint presentation", "powerpoint_tools", "tool_read_powerpoint", "enable_powerpoint"),
    ".pdf": ("PDF document", "as_is_document_tools", "tool_read_document_content", "enable_as_is_document"),
    ".pbix": ("Power BI model", "powerbi_tools", "tool_powerbi_read_model", "enable_powerbi"),
    ".pbit": ("Power BI model", "powerbi_tools", "tool_powerbi_read_model", "enable_powerbi"),
    ".eml": ("email message", "outlook_tools", "tool_outlook_read_email", "enable_outlook"),
    ".msg": ("email message", "outlook_tools", "tool_outlook_read_email", "enable_outlook"),
}

# Extensionless or unknown-binary kinds get a generic hint.
_GENERIC_BINARY_HINT = "a dedicated reader tool for that file type"


def init_tools_library(config: dict = None) -> None:
    return None


def _get_workspace_root() -> Path:
    """
    Resolves the sandbox root. The orchestrator chdirs into the active
    workspace (whatever directory the user selected for the discussion)
    immediately before invoking any tool, so CWD is authoritative regardless
    of its name. Standalone execution (no orchestrator) falls back to
    ./data_workspace.
    """
    cwd = Path.cwd()
    if cwd.is_dir():
        return cwd
    return Path("./data_workspace").resolve()


def _resolve_workspace_path(file_name: str) -> Optional[Path]:
    """
    Confines a user-supplied path to the workspace sandbox.
    Blocks traversal ('..'), absolute escapes, and hidden/system directories.
    Returns None when the path is unsafe or the file does not exist.
    """
    if not file_name or not isinstance(file_name, str):
        return None

    root = _get_workspace_root()
    clean = file_name.replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return None
    if _HIDDEN_PART_RE.search(clean):
        return None

    try:
        candidate = (root / clean).resolve()
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _not_found_error(file_name: str) -> Dict[str, Any]:
    """
    Builds a structured 'not found / refused' error that names the sandbox
    root actually used, so failures are diagnosable without inspecting CWD.
    """
    root = _get_workspace_root()
    return {
        "success": False,
        "error": (
            f"File '{file_name}' not found under workspace root '{root}'. "
            f"The path may be missing, or it was refused because it escapes "
            f"the sandbox or targets a hidden directory (.git, .versions, "
            f"__pycache__)."
        ),
    }


def _looks_binary(path: Path) -> bool:
    """
    Returns True when the file head cannot be interpreted as human-readable
    text. Detects NUL bytes (definitive for binary) and a high ratio of
    non-UTF-8-decodable bytes within the first _SNIFF_BYTES.
    """
    try:
        head = path.read_bytes()[:_SNIFF_BYTES]
    except Exception:
        # If we cannot even read bytes, let downstream report the error.
        return False
    if not head:
        return False
    if b"\x00" in head:
        return True
    try:
        head.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Count how many bytes fail UTF-8; a small tail truncation in an
        # otherwise-text file is not enough to call it binary.
        sample = head.decode("utf-8", errors="replace")
        bad = sum(1 for ch in sample if ch == "\ufffd")
        return bad / max(len(sample), 1) > 0.30


def _binary_metadata(path: Path, file_name: str) -> Dict[str, Any]:
    """
    Builds a structured metadata response for a binary file. When a dedicated
    reader toolset exists for the format, it is reported as a *conditional*
    suggestion: the toolset is only callable if it is mounted in the current
    session (i.e. its capability flag is enabled). Otherwise it is reported as
    metadata only.
    """
    ext = path.suffix.lower()
    entry = _BINARY_KIND_BY_EXT.get(ext)
    try:
        size = path.stat().st_size
    except OSError:
        size = -1

    if entry is None:
        kind = "binary file"
        recommended_tool = None
        metadata = {
            "success": False,
            "is_binary": True,
            "file_name": file_name,
            "file_kind": kind,
            "extension": ext,
            "size_bytes": size,
            "recommended_tool": None,
            "error": (
                f"Cannot read '{file_name}' as text: it is binary "
                f"(extension '{ext or 'none'}'). It cannot be inspected as "
                f"plain text; use {_GENERIC_BINARY_HINT} that supports this format."
            ),
        }
        return metadata

    kind, toolset, reader, flag = entry
    recommended_tool = f"{toolset}.{reader}"
    metadata = {
        "success": False,
        "is_binary": True,
        "file_name": file_name,
        "file_kind": kind,
        "extension": ext,
        "size_bytes": size,
        # The reader tool is only a *candidate*: it is usable only when its
        # toolset is actually mounted in this session (flag enabled). Callers
        # must verify it is present among the active tools before invoking it.
        "recommended_tool": recommended_tool,
        "recommended_toolset": toolset,
        "required_flag": flag,
        "error": (
            f"Cannot read '{file_name}' as text: it is a binary {kind} "
            f"(extension '{ext}'). This inspect_text tool reads plain text "
            f"only and cannot extract this format. Do NOT guess its content. "
            f"If a '{kind}' reader tool is among your currently active tools "
            f"(the '{toolset}' toolset is mounted when the '{flag}' capability "
            f"is enabled), use it to read the file. If no such reader tool is "
            f"active, the file cannot be inspected here; tell the user the "
            f"'{flag}' capability must be enabled to read '{file_name}'."
        ),
    }
    return metadata


def _load_text_or_metadata(path: Path, file_name: str) -> Dict[str, Any]:
    """
    Unified loader: returns {'text': <str>} for readable text files or
    {'binary': <metadata dict>} for binary files. On read failure returns
    {'error': <message>}. Callers branch on the single populated key.
    """
    if _looks_binary(path):
        return {"binary": _binary_metadata(path, file_name)}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as read_err:
        return {"error": f"Failed to read '{file_name}': {read_err}"}
    return {"text": text}


def _windowed_header(file_name: str, total_units: int, unit_name: str, start: int, end: int) -> str:
    stripped = total_units - (end - start + 1)
    suffix = f" ({stripped} {unit_name} outside window)" if stripped > 0 else " (full file)"
    return f"[{file_name} | {unit_name} {start}-{end} of {total_units}{suffix}]\n"


def _bounded_preview(text: str) -> str:
    if len(text) <= _MAX_RETURN_CHARS:
        return text
    head = text[:_MAX_RETURN_CHARS // 2]
    tail = text[-_MAX_RETURN_CHARS // 2:]
    stripped = len(text) - _MAX_RETURN_CHARS
    return (
        f"{head}\n... [result window limit: {stripped} middle characters omitted — "
        f"narrow your range or use tool_read_chars for precise offsets] ...\n{tail}"
    )


def tool_read_lines(
    file_name: str = "",
    start_line: int = 1,
    end_line: int = 0,
) -> Dict[str, Any]:
    """
    Reads an inclusive 1-based line range from a text file in the workspace.

    Use this to inspect a specific region of a stripped tool output (.log)
    or any workspace text file without loading the whole file.

    Args:
        file_name (str): Name of the text file to read (relative to the workspace root). Path traversal is blocked.
        start_line (int): First line to return (1-based). Values below 1 are clamped to 1.
        end_line (int): Last line to return (inclusive). 0 or values below start_line mean 'start_line + 49' (a 50-line window).
    """
    resolved = _resolve_workspace_path(file_name)
    if resolved is None:
        return _not_found_error(file_name)

    loaded = _load_text_or_metadata(resolved, file_name)
    if "binary" in loaded:
        return loaded["binary"]
    if "error" in loaded:
        return {"success": False, "error": loaded["error"]}
    text = loaded["text"]

    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return {"success": True, "output": f"[{file_name} is empty]"}

    start = max(1, int(start_line))
    if not end_line or int(end_line) < start:
        end = start + 49
    else:
        end = int(end_line)
    end = min(end, total)

    selected = lines[start - 1:end]
    header = _windowed_header(file_name, total, "lines", start, end)
    body = "\n".join(selected)
    return {"success": True, "output": _bounded_preview(header + body)}


def tool_read_chars(
    file_name: str = "",
    char_start: int = 0,
    char_end: int = 0,
) -> Dict[str, Any]:
    """
    Reads a character-offset window from a text file in the workspace.

    Use this when you need a byte-precise slice (e.g. the stripped middle of
    a windowed tool output, or a specific offset reported by a previous tool).

    Args:
        file_name (str): Name of the text file to read (relative to the workspace root). Path traversal is blocked.
        char_start (int): First character offset to return (0-based). Negative values are clamped to 0.
        char_end (int): Last character offset (exclusive). 0 or values below char_start mean 'char_start + 20000'.
    """
    resolved = _resolve_workspace_path(file_name)
    if resolved is None:
        return _not_found_error(file_name)

    loaded = _load_text_or_metadata(resolved, file_name)
    if "binary" in loaded:
        return loaded["binary"]
    if "error" in loaded:
        return {"success": False, "error": loaded["error"]}
    text = loaded["text"]

    total = len(text)
    if total == 0:
        return {"success": True, "output": f"[{file_name} is empty]"}

    start = max(0, int(char_start))
    if not char_end or int(char_end) <= start:
        end = start + _MAX_RETURN_CHARS
    else:
        end = int(char_end)
    end = min(end, total)

    selected = text[start:end]
    header = _windowed_header(file_name, total, "characters", start, end)
    return {"success": True, "output": _bounded_preview(header + selected)}


def tool_grep_file(
    file_name: str = "",
    pattern: str = "",
    context_lines: int = _DEFAULT_CONTEXT_LINES,
) -> Dict[str, Any]:
    """
    Searches a workspace text file for a regex pattern and returns each match
    with surrounding context lines (grep -C behavior).

    Use this to locate a symbol, error, or value inside a large stripped log,
    then follow up with tool_read_lines for the exact region.

    Args:
        file_name (str): Name of the text file to search (relative to the workspace root). Path traversal is blocked.
        pattern (str): Python regular expression to search for. Required.
        context_lines (int): Number of context lines before and after each match. Default 3, max 50.
    """
    resolved = _resolve_workspace_path(file_name)
    if resolved is None:
        return _not_found_error(file_name)

    if not pattern or not isinstance(pattern, str):
        return {"success": False, "error": "The 'pattern' parameter is empty. Provide a regular expression to search for."}

    try:
        regex = re.compile(pattern)
    except re.error as compile_err:
        return {"success": False, "error": f"Invalid regular expression '{pattern}': {compile_err}"}

    loaded = _load_text_or_metadata(resolved, file_name)
    if "binary" in loaded:
        return loaded["binary"]
    if "error" in loaded:
        return {"success": False, "error": loaded["error"]}
    text = loaded["text"]

    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return {"success": True, "output": f"[{file_name} is empty]"}

    ctx = max(0, min(int(context_lines), _MAX_CONTEXT_LINES))
    match_line_numbers: List[int] = []
    for idx, line in enumerate(lines):
        if regex.search(line):
            match_line_numbers.append(idx)

    if not match_line_numbers:
        return {
            "success": True,
            "output": (
                f"[no matches for pattern '{pattern}' in {file_name} "
                f"({total} lines searched)]"
            ),
        }

    merged_spans: List[List[int]] = []
    for line_idx in match_line_numbers:
        span_start = max(0, line_idx - ctx)
        span_end = min(total - 1, line_idx + ctx)
        if merged_spans and span_start <= merged_spans[-1][1] + 1:
            merged_spans[-1][1] = max(merged_spans[-1][1], span_end)
        else:
            merged_spans.append([span_start, span_end])

    blocks: List[str] = [f"[{file_name} | {len(match_line_numbers)} match(es) for '{pattern}']\n"]
    for span_start, span_end in merged_spans[:20]:
        blocks.append(f"--- lines {span_start + 1}-{span_end + 1} ---")
        for line_idx in range(span_start, span_end + 1):
            marker = ">" if line_idx in set(match_line_numbers) else " "
            blocks.append(f"{marker}{line_idx + 1:>6}| {lines[line_idx]}")
    if len(merged_spans) > 20:
        blocks.append(f"... [{len(merged_spans) - 20} more match region(s) omitted — narrow the pattern] ...")

    return {"success": True, "output": _bounded_preview("\n".join(blocks))}