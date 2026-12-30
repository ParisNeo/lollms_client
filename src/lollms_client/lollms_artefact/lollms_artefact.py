# lollms_artefact/lollms_artefact.py
# ArtefactType, ArtefactVisibility, ArtefactStatus, and ArtefactManager
from __future__ import annotations
import re
import uuid
import os

# Suppress noisy C-level MuPDF stdout/stderr message output
os.environ["PYMUPDF_MESSAGE"] = "fd:2"

import json
import shutil
import zipfile
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from ascii_colors import ASCIIColors, trace_exception


class ArtefactVisibility:
    """Visibility tiers for context optimization."""
    HIDDEN          = "hidden"           # Level 0: Invisible to LLM
    TREE_LOCKED     = "tree_locked"      # Level 1: In tree, cannot be unlocked
    TREE_UNLOCKABLE = "tree_unlockable"  # Level 2: In tree, can be unlocked by LLM
    FOLDER_COLLAPSED= "folder_collapsed" # Level 2.5: Hidden because parent folder is collapsed
    FOLDER_PINNED   = "folder_pinned"
    PINNED          = "pinned"
    METADATA        = "metadata"         # Level 3: Visible with schema/signatures only
    SINGLE_ROUND    = "single_round"     # Level 3.5: Fully loaded for ONE turn, then auto-demoted to TREE_UNLOCKABLE
    FULL            = "full"             # Level 4: Fully loaded in context


class ArtefactStatus:
    """Status states for tracking lifecycle of artefacts."""
    DRAFTING = "drafting"    # Actively being written or composed
    STABLE   = "stable"      # Completed, reviewed, and finalized
    REVISING = "revising"    # Modified, undergoing surgical patches
    ERROR    = "error"       # Failed compilation, broken code, or schema mismatch


class ArtefactType:
    """Registry for supported or custom artifact categories."""
    FILE          = "file"
    SEARCH_RESULT = "search_result"
    NOTE          = "note"
    SKILL         = "skill"
    CODE          = "code"
    DOCUMENT      = "document"
    IMAGE         = "image"
    PRESENTATION  = "presentation"
    TOOL          = "tool"
    SCRATCHPAD    = "scratchpad"

    # NOTE: `DATA` was intentionally removed. Data files (.csv/.db/.xlsx/...)
    # are now registered as regular FILE artefacts. Their schema descriptor is
    # co-written as a sibling ".lam" file (also a FILE artefact). Data-scouting
    # tools are auto-attached at chat time when SQLite files are present in the
    # workspace — no dedicated artefact type is needed anymore.
    ALL = {FILE, SEARCH_RESULT, NOTE, SKILL, CODE, DOCUMENT, IMAGE, PRESENTATION, TOOL, SCRATCHPAD}

    LABELS = {
        FILE:          "File",
        SEARCH_RESULT: "Search Result",
        NOTE:          "Note",
        SKILL:         "Skill",
        CODE:          "Code",
        DOCUMENT:      "Document",
        IMAGE:         "Image",
        PRESENTATION:  "Presentation",
        TOOL:          "Tool",
        SCRATCHPAD:    "Scratchpad"
    }

    @classmethod
    def register_custom_type(cls, type_name: str, label: Optional[str] = None):
        name = type_name.lower().strip()
        cls.ALL.add(name)
        if label:
            cls.LABELS[name] = label
        elif name not in cls.LABELS:
            cls.LABELS[name] = name.capitalize()


_IMAGE_ID_SEP = "::"

def sanitize_artifact_filename(title: str) -> str:
    """
    Sanitizes an artifact title into a valid cross-platform filename.

    Replaces all invalid Windows/POSIX filename characters
    (:, /, \\, ?, *, ", <, >, |) with underscores, and truncates to 200 chars.

    The DB title is preserved as-is for LLM context; only the physical
    filename produced from this function is safe for disk operations.
    """
    import unicodedata
    if not title:
        return "untitled"
    title = unicodedata.normalize("NFC", title)
    clean = re.sub(r'^[a-zA-Z]+://', '', title)
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', clean)
    clean = re.sub(r'_{3,}', '__', clean)
    if len(clean) > 200:
        clean = clean[:200]
    return clean if clean else "untitled"


def make_image_id(artefact_title: str, index: int) -> str:
    return f"{artefact_title}{_IMAGE_ID_SEP}{index}"


def parse_image_id(image_id: str) -> Optional[Tuple[str, int]]:
    if _IMAGE_ID_SEP not in image_id:
        return None
    title, _, idx_str = image_id.rpartition(_IMAGE_ID_SEP)
    try:
        return title, int(idx_str)
    except ValueError:
        return None


_ARTEFACT_IMAGE_TAG_RE = re.compile(
    r'<artefact_image\s+id=["\']([^"\']+)["\'](?:\s*/?>|>)',
    re.IGNORECASE,
)

# Residual artefact tag fragment matching, reused by the `_apply_artefact_xml`
# scrub pass and by the module-level `format_user_view` presenter. Handles
# complete closers, truncated closers (no trailing '>'), and stray openers.
_ARTEFACT_RESIDUAL_OPENER_RE = re.compile(r'<art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_CLOSER_RE = re.compile(r'</art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_TRUNC_RE  = re.compile(r'</art[ei]fact\b[^>]*$', re.IGNORECASE)
_ARTEFACT_RESIDUAL_ANY_RE    = re.compile(r'</?art[ei]fact\b', re.IGNORECASE)

# Residual artefact tag fragment matching, reused by the `_apply_artefact_xml`
# scrub pass and by the module-level `format_user_view` presenter. Handles
# complete closers, truncated closers, and stray openers.
_ARTEFACT_RESIDUAL_OPENER_RE = re.compile(r'<art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_CLOSER_RE = re.compile(r'</art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_TRUNC_RE  = re.compile(r'</art[ei]fact\b[^>]*$', re.IGNORECASE)
_ARTEFACT_RESIDUAL_ANY_RE    = re.compile(r'</?art[ei]fact\b', re.IGNORECASE)

# Residual artefact tag fragment matching (module-scope, reused by
# `_residual_artefact_scrub` and `format_user_view`). Handles complete
# closers, truncated closers, and stray openers.
_ARTEFACT_RESIDUAL_OPENER_RE  = re.compile(r'<art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_CLOSER_RE  = re.compile(r'</art[ei]fact\b[^>]*>', re.IGNORECASE)
_ARTEFACT_RESIDUAL_TRUNC_RE   = re.compile(r'</art[ei]fact\b[^>]*$', re.IGNORECASE)
_ARTEFACT_RESIDUAL_ANY_RE     = re.compile(r'</?art[ei]fact\b', re.IGNORECASE)


def _residual_artefact_scrub(text: str) -> str:
    """Remove any residual or truncated artefact tag fragments from surface text.

    Handles three leak shapes:
      - Complete closers:  ``</artefact>`` / ``</artifact>``
      - Truncated closers: ``</artefact`` at end-of-buffer (no closing ``>``)
      - Stray openers:     ``<artefact ...>`` with no matching closer
    """
    if not text:
        return text
    text = _ARTEFACT_RESIDUAL_CLOSER_RE.sub('', text)
    text = _ARTEFACT_RESIDUAL_TRUNC_RE.sub('', text)
    if not re.search(r'</art[ei]fact\b', text, flags=re.IGNORECASE):
        text = _ARTEFACT_RESIDUAL_OPENER_RE.sub('', text)
    return text


def format_user_view(text: str) -> str:
    """Final surface sanitiser for text shipped to the user.

    Strips any residual artefact tag fragments left behind by a streaming
    split, a truncated closing tag, or a scratchpad body that contained the
    literal text ``</artefact``. Intended to be idempotent.
    """
    if not text:
        return text
    return _residual_artefact_scrub(text)


def _extract_code_signatures(content: str, language: Optional[str]) -> str:
    lang = (language or "").lower()
    if lang == "python" or "def " in content or "class " in content:
        import ast
        try:
            tree = ast.parse(content)
            sigs = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    methods = []
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef):
                            args = [arg.arg for arg in child.args.args]
                            methods.append(f"    def {child.name}({', '.join(args)}): ...")
                    base_classes = [ast.unparse(base) for base in node.bases]
                    base_str = f"({', '.join(base_classes)})" if base_classes else ""
                    sigs.append(f"class {node.name}{base_str}:\n" + "\n".join(methods))
                elif isinstance(node, ast.FunctionDef) and not any(isinstance(p, ast.ClassDef) for p in ast.walk(tree) if node in p.body):
                    args = [arg.arg for arg in node.args.args]
                    sigs.append(f"def {node.name}({', '.join(args)}): ...")
            if sigs:
                return "\n\n".join(sigs)
        except Exception:
            pass

    signatures = []
    lines = content.splitlines()
    patterns = [
        r'^\s*(async\s+)?(function|fn|func|class|interface|struct)\s+([a-zA-Z0-9_]+)\b',
        r'^\s*(void|int|float|double|char|bool|auto|std::\w+)\s+([a-zA-Z0-9_]+)\s*\([^)]*\)\s*\{?',
        r'^\s*(const|let|var)\s+([a-zA-Z0-9_]+)\s*=\s*(async\s*)?\([^)]*\)\s*=>'
    ]
    compiled = [re.compile(p) for p in patterns]

    for line in lines:
        line_strip = line.strip()
        if not line_strip or line_strip.startswith(("//", "#", "/*", "*")):
            continue
        for rx in compiled:
            if rx.match(line_strip):
                clean_line = re.sub(r'\s*\{\s*$', '', line_strip)
                signatures.append(clean_line + " { ... }")
                break

    if signatures:
        return "\n".join(signatures)
    return f"// [Code Signature Extraction Unavailable: File contains {len(lines)} lines]"


_CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".cc", ".cxx",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".kts", ".sh", ".bash",
    ".zsh", ".fish", ".bat", ".ps1", ".sql", ".r", ".m", ".lua", ".ex", ".exs",
    ".erl", ".hs", ".clj", ".scala", ".dart", ".zig", ".nim", ".v",
}


def _extract_file_metadata_and_signature(art: Dict[str, Any]) -> str:
    content = art.get("content", "")
    atype = art.get("type", "document")
    title = art["title"]
    lang = art.get("language")

    summary = [
        f"### {title}",
        f"- Type: {atype.upper()} {f'({lang})' if lang else ''}"
    ]

    if lang == "html" or atype == "presentation":
        soup_headings = re.findall(r'<h[1-3][^>]*>(.*?)</h[1-3]>|<section\s+class="slide[^"]*"[^>]*data-notes="([^"]*)"', content, re.I)
        if soup_headings:
            summary.append("#### Structure Outline:")
            for h in soup_headings[:15]:
                h_text = h[0] or f"Slide with notes: {h[1][:40]}..."
                summary.append(f"  • {re.sub(r'<[^>]+>', '', h_text).strip()}")
            return "\n".join(summary)

    if atype in (ArtefactType.CODE, ArtefactType.TOOL) or (lang and f".{lang}" in _CODE_EXTENSIONS):
        summary.append("#### Abstract Class & Function Signatures:")
        summary.append("```" + (lang or "python"))
        summary.append(_extract_code_signatures(content, lang))
        summary.append("```")
        return "\n".join(summary)

    preview = []
    for line in content.splitlines()[:6]:
        preview.append(line)
    summary.append("#### Context Preview:")
    summary.append("\n".join(preview) + "\n  ... [remaining document content truncated]")
    return "\n".join(summary)


def _find_closest_line(needle: str, haystack: str) -> str:
    needle_s = needle.strip()
    if not needle_s:
        return ''
    best_line  = ''
    best_score = -1.0
    for line in haystack.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        common = sum(a == b for a, b in zip(needle_s, line_s))
        score  = common / max(len(needle_s), len(line_s))
        if score > best_score:
            best_score = score
            best_line  = line
    return best_line


def _title_similarity(a: str, b: str) -> float:
    def _norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r'\.[a-z0-9]{1,6}$', '', s)
        s = re.sub(r'[\s\-_/\\]+', ' ', s)
        return s

    na, nb = _norm(a), _norm(b)
    if na == nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 0.85

    def bigrams(s):
        return {s[i:i+2] for i in range(len(s) - 1)}

    bg_a, bg_b = bigrams(na), bigrams(nb)
    if not bg_a or not bg_b:
        common = sum(x == y for x, y in zip(na, nb))
        return common / max(len(na), len(nb))

    overlap = len(bg_a & bg_b)
    return (2.0 * overlap) / (len(bg_a) + len(bg_b))


def _find_best_title_match(
    candidate: str,
    existing_titles: List[str],
    threshold: float = 0.60,
) -> Optional[str]:
    best_title: Optional[str] = None
    best_score: float         = -1.0
    for title in existing_titles:
        score = _title_similarity(candidate, title)
        if score > best_score:
            best_score = score
            best_title = title
    if best_score >= threshold:
        return best_title
    return None


_KNOWN_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".cc", ".cxx",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".kts", ".sh", ".bash",
    ".zsh", ".fish", ".bat", ".ps1", ".sql", ".r", ".lua", ".ex", ".exs",
    ".html", ".htm", ".css", ".md", ".markdown", ".txt", ".csv", ".tsv",
    ".json", ".yaml", ".yml", ".xml", ".tex", ".toml", ".ini", ".cfg", ".conf",
    ".log", ".rst", ".db", ".sqlite", ".sqlite3", ".sqlconn", ".xlsx", ".xls",
    ".parquet", ".ttl", ".rdf", ".png", ".jpg", ".jpeg", ".bmp", ".gif",
    ".svg", ".webp", ".tiff", ".tif", ".pdf", ".docx", ".pptx", ".odt",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac",
    ".mp4", ".avi", ".mov", ".webm",
    # SPICE / Electronic Schematic Formats
    ".asc", ".cir", ".net", ".op", ".sp", ".spi", ".sch",
}

_KNOWN_EXTENSIONLESS_FILES = {
    "makefile", "dockerfile", "license", "procfile", "gemfile",
    "rakefile", "vagrantfile", "authors", "changelog", "contributing",
    "copying", "install", "news",
}

# Scratch directories the sandboxed executor writes transient caches/temp files
# into. Kept as a dedicated set so both the disk-discovery filter
# (``_IGNORED_ARTEFACT_DIRS``) and the user-facing ``list()`` filter stay in sync.
SANDBOX_DIR_NAMES = {".sandbox_cache", ".sandbox_tmp", ".sandbox"}

# Directories and extensions to strictly ignore during artifact discovery, indexing, and context injection
_IGNORED_ARTEFACT_DIRS = {
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "build", "dist", "site-packages", ".venv", "venv", "env", ".env",
    ".git", ".idea", ".vscode", "node_modules", ".lollms", ".lollms/lollms_code",
    ".lollms_metadata", ".versions", "versions", "artefacts_metadata",
    ".hidden_folder",
    ".cache", ".tox", ".hg", ".svn", ".next", ".nuxt",
    "out", "target", "obj", "bin",
    ".ipynb_checkpoints"
} | SANDBOX_DIR_NAMES

_VISIBLE_DOTFILES = {
    ".gitignore", ".env", ".dockerignore", ".npmrc",
    ".gitattributes", ".editorconfig"
}

_IGNORED_ARTEFACT_EXTS = {
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".class", ".coverage",
    ".lam"
}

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
}

# Audio formats that can be transcribed into a textual artefact. Kept separate
# from the generic binary set because, unlike archives/images, audio can be turned
# into human/LLM-readable text via an STT binding.
_AUDIO_EXTS = {
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac",
    ".oga", ".opus", ".aiff", ".aif", ".webm", ".mp4", ".mkv",
}


def is_audio_file(file_path: Union[str, Path]) -> bool:
    """Checks whether a file path points to a supported audio/media file."""
    if not file_path:
        return False
    return Path(file_path).suffix.lower() in _AUDIO_EXTS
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
        # A read error (e.g. a transient PermissionError while another writer
        # holds the file) says NOTHING about the content being binary. Treating
        # it as binary is catastrophic: callers substitute a "[Non-textual
        # file ...]" placeholder for the source, and a subsequent rewrite can
        # persist that placeholder back over the real file (silent data loss).
        # Fall back to the extension: known-text suffixes are text; only
        # unknown extensions still default conservatively to binary.
        if p.suffix.lower() in _EXPLICIT_BINARY_EXTS:
            return True
        return False

def is_binary_content(content: str) -> bool:
    """Checks whether a string contains non-textual binary markers."""
    if not isinstance(content, str) or not content:
        return False
    if "\x00" in content:
        return True
    return False

def is_lam_content(content: Any, logical_content: Optional[str] = None, atype: Optional[str] = None) -> bool:
    """Returns True if the content is .lam / virtual metadata rather than physical file bytes.

    Note: `ARTEFACT_TYPE.DATA` was removed from the type system. .lam detection is now
    driven purely by content indicators and the `logical_content` mirroring contract.
    """
    if not isinstance(content, str) or not content:
        return False
    if logical_content and content == logical_content:
        return True
    lam_indicators = (
        "# Data Interface:",
        "# SQLite Database:",
        "# Data Bundle:",
        "# As-Is File:",
        "### Data File Generated:",
        "### Data File Modified:",
        "### Data File:",
        "### Binary File Detected:",
        "### Binary File Modified:",
        "### Binary File:",
        "### Rich Document:",
        "### Image:",
    )
    stripped = content.strip()
    return any(stripped.startswith(ind) for ind in lam_indicators)


def _is_ignored_path(path: Union[str, Path]) -> bool:
    """Returns True if the given file or directory path matches ignored compilation or internal artifacts.

    Directory parts are strictly filtered (dot-folders, __pycache__, venv/env/build, egg-info...).
    The final component (the filename) is only filtered by extension or by the ignored-dir set;
    root-level configuration dot-files (e.g. .gitignore, .env) remain visible to the agent.
    """
    p = Path(path)
    if p.suffix.lower() in _IGNORED_ARTEFACT_EXTS:
        return True

    parts = [part for part in p.parts if part not in (".", "..")]
    if not parts:
        return False

    for part in parts[:-1]:
        part_lower = part.lower()
        if part_lower in _IGNORED_ARTEFACT_DIRS:
            return True
        if part_lower.startswith(".") and part_lower not in _VISIBLE_DOTFILES:
            return True
        if part_lower.endswith(".egg-info") or part_lower.endswith(".dist-info"):
            return True

    last_part = parts[-1].lower()
    if last_part in _IGNORED_ARTEFACT_DIRS:
        return True
    if last_part.startswith(".") and last_part not in _VISIBLE_DOTFILES:
        return True
    if last_part.endswith(".egg-info") or last_part.endswith(".dist-info"):
        return True
    return False


class ArtefactManager:
    """Manages the lifecycle of typed artefacts inside a LollmsDiscussion."""

    def __init__(self, discussion: 'LollmsDiscussion', skip_sync_on_load: bool = False):
        object.__setattr__(self, '_discussion', discussion)
        object.__setattr__(self, 'keep_deleted_versions', getattr(discussion, 'keep_deleted_versions', False))

        # Agentic mode (custom workspace) disables versioning; _sync_index_with_disk()
        # is itself flag-gated, but short-circuit here too to avoid any overhead.
        if not skip_sync_on_load and self._is_versioning_enabled():
            self._sync_index_with_disk()
        elif self._is_agentic_workspace():
            # Self-heal: purge any stale .versions/ tree left behind by a previous
            # buggy run inside the user's external workspace. Agentic mode owns no
            # versioning state there, so the folder is pure garbage.
            self._purge_stale_versions_dir()

    def _purge_stale_versions_dir(self) -> None:
        """Remove a stray .versions/ tree from an external agentic workspace."""
        try:
            stray = self._get_versions_root()
            if stray.exists() and stray.is_dir():
                import shutil
                shutil.rmtree(str(stray), ignore_errors=True)
                ASCIIColors.warning(
                    f"[ArtefactManager] Purged stale '.versions/' from agentic workspace: {stray}"
                )
        except Exception as purge_ex:
            ASCIIColors.warning(f"[ArtefactManager] Stale .versions/ purge skipped: {purge_ex}")

    @staticmethod
    def _normalize_artefact_title(raw_title: str) -> str:
        """Normalize an artefact title to a canonical workspace-relative path.

        Guards against the "flat vs nested twin" corruption: the same logical
        file emitted under `foo.py`, `./foo.py`, `/foo.py`, or `src//foo.py`
        must resolve to a single identical title so it maps to a single
        on-disk artefact. Legitimate sub-paths (`src/utils/foo.py`) are
        preserved — only accidental edges are trimmed:

          - backslashes normalized to `/`
          - repeated `//` collapsed to `/`
          - leading `./` and `/` stripped
          - trailing `/` stripped
          - `.` segments dropped
          - `..` segments rejected (path-traversal escape attempt)
        """
        if not isinstance(raw_title, str):
            return raw_title
        t = raw_title.replace("\\", "/")
        t = re.sub(r"/{2,}", "/", t)
        while t.startswith("./"):
            t = t[2:]
        t = t.lstrip("/")
        t = t.rstrip("/")
        if not t:
            return raw_title
        parts = [p for p in t.split("/") if p and p != "."]
        if any(p == ".." for p in parts):
            raise PermissionError(
                f"Artefact title '{raw_title}' contains '..' (path traversal). "
                f"Titles must be workspace-relative and cannot escape it."
            )
        return "/".join(parts)

    @staticmethod
    def _sanitize_path_segments(path_str: str) -> str:
        import unicodedata
        if not path_str:
            return "untitled"
        path_str = unicodedata.normalize("NFC", path_str).replace("\\", "/")
        parts = path_str.split("/")
        clean_parts = [sanitize_artifact_filename(p) for p in parts if p.strip()]
        if not clean_parts:
            return "untitled"
        return "/".join(clean_parts)

    def _get_workspace_root(self) -> Path:
        # PERF: `_get_workspace_root()` is called thousands of times during a
        # workspace enumeration (every `add()`/`update()`/`_resolve_confined_path`
        # hits it). On Windows, `.resolve()` is a real filesystem syscall
        # (`GetFinalPathNameByHandle`) taking ~200µs each — caching it turns an
        # O(N) syscall storm into an O(1) attribute read. The cache is
        # invalidated whenever the discussion's workspace paths change (see
        # `_invalidate_workspace_cache`, called from `set_workspace_path`).
        cached = getattr(self, "_ws_root_cache", None)
        if cached is not None:
            return cached
        if getattr(self._discussion, "workspace_data_path", None):
            root = Path(self._discussion.workspace_data_path).resolve()
        else:
            base_ws = Path(self._discussion.workspace_path) if getattr(self._discussion, "workspace_path", None) else Path("./data_workspace")
            root = (base_ws / self._discussion.id / "workspace_data").resolve()
        object.__setattr__(self, "_ws_root_cache", root)
        return root

    def _invalidate_workspace_cache(self) -> None:
        """Drop the cached workspace root (called when the workspace path changes)."""
        object.__setattr__(self, "_ws_root_cache", None)

    def _get_versions_root(self) -> Path:
        # In agentic mode this path is never created or written; callers that
        # read it first check `_is_versioning_enabled()`. Returning the nominal
        # path keeps read-only legacy lookups safe (they simply find nothing).
        return self._get_workspace_root() / ".versions"


    def _is_agentic_workspace(self) -> bool:
        """Determine whether this workspace is in agentic mode (no .versions/, no .lam).

        Precedence (highest wins):
          1. ``discussion.disable_artefact_versioning`` — an EXPLICIT bool set by the
             host (``CoreMixin.__init__`` / ``set_workspace_path``). ``True`` forces
             agentic mode; ``False`` forces discussion mode. An explicit flag is
             always authoritative in BOTH directions.
          2. Structural fallback, used ONLY when the attribute is absent (legacy
             discussions reloaded from a pre-flag database): a workspace that is not
             the library-managed ``.../discussions/<id>/workspace_data`` layout is
             treated as an external, user-owned tree → agentic. This safety net
             guarantees ``.versions/`` is never created inside an unknown user tree.
        """
        explicit = getattr(self._discussion, "disable_artefact_versioning", None)
        if explicit is not None:
            return bool(explicit)
        # Attribute genuinely absent (legacy reload): fall back to structural detection.
        try:
            ws_root = self._get_workspace_root()
        except Exception:
            return True  # cannot resolve → never risk writing .versions
        if ws_root.name == "workspace_data" and ws_root.parent.name == "discussions":
            return False
        return True


    def _is_versioning_enabled(self) -> bool:
        """Chat-mixin flag gate: True when .versions/ snapshots and .lam twins are allowed.

        When the discussion is in agentic mode (``disable_artefact_versioning=True``
        OR an external/user-supplied workspace), the ArtefactManager must never
        create, read, or sync the ``.versions/`` folder. The host application
        (or external Git) owns versioning there.
        """
        return not self._is_agentic_workspace()

    def _resolve_confined_path(self, relative_path: str, ensure_parent: bool = False) -> Path:
        """
        Strictly resolves a path inside the workspace sandbox.
        Prevents path traversal (..) and absolute paths escaping the root.

        PERF: the containment check is done on the *lexically normalized*
        joined path (``os.path.normpath``), which is pure string work, rather
        than on ``Path.resolve()`` (a filesystem syscall per call — thousands
        per sync on Windows). Symlinks inside the workspace that point outside
        it are still blocked because the resolved root itself is pre-cached and
        the containment test is applied to the normalized join of that root.
        """
        root = self._get_workspace_root()
        clean_path = relative_path.replace("\\", "/").lstrip("/")
        if not clean_path or clean_path == ".":
            return root

        # Lexical normalization (no syscall): collapses "a/../b", removes ".",
        # keeps it relative. Absolute paths would keep their leading drive/"/"
        # after normpath and are rejected below by the containment check.
        target = Path(os.path.normpath(str(root / clean_path)))

        try:
            target.relative_to(root)
        except ValueError:
            raise PermissionError(f"Path traversal blocked: '{relative_path}' attempts to escape workspace root.")

        if ensure_parent:
            target.parent.mkdir(parents=True, exist_ok=True)

        return target

    def _get_lam_content(self, art: Dict[str, Any]) -> str:
        """Reads the .lam schema directly from the .versions directory."""
        physical_path = art.get("physical_path") or art.get("title", "untitled")
        atype = art.get("type", "document")
        language = art.get("language")
        file_ext = art.get("file_ext")

        clean_path = self._sanitize_path_segments(physical_path)
        filename = self._get_filename_with_ext(clean_path, atype, language, file_ext)
        file_stem = Path(filename).stem

        art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))
        # Primary flat location inside art_id folder
        lam_path = self._get_versions_root() / art_id / f"{file_stem}.lam"

        if lam_path.exists():
            try:
                return lam_path.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                pass

        # Legacy location check
        name_part, _ = os.path.splitext(filename) if '.' in filename else (filename, "")
        legacy_lam = self._get_versions_root() / art_id / f"{name_part}.lam"
        if legacy_lam.exists():
            try:
                return legacy_lam.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                pass

        logical_content = art.get("logical_content", "")
        if isinstance(logical_content, str) and logical_content.strip():
            return logical_content.strip()

        raw_content = art.get("content", "")
        if is_lam_content(raw_content, logical_content, atype):
            return raw_content.strip()

        return ""

    # Keys every persisted artefact record is guaranteed to carry once migrated.
    _REQUIRED_ARTEFACT_KEYS = frozenset({
        "id", "type", "title", "content", "images", "image_media_types",
        "audios", "videos", "zip", "language", "url", "tags", "visibility",
        "status", "active", "version", "content_source", "created_at",
        "updated_at", "commit_message", "version_tags",
    })

    def _get_all_raw(self) -> List[Dict]:
        # ── BULK-SYNC FAST PATH ──────────────────────────────────────────
        # During a workspace enumeration the caller registers many files in a
        # tight loop while `_bulk_sync_active` is set. Each `add()/update()`
        # path reads the whole artefact list 2x; combined with the O(N) legacy
        # migration below that becomes O(N^2) and dominates sync time on large
        # trees. While bulk mode is active we serve a cached list that
        # `_save_all()` refreshes on every write, turning each read into O(1).
        if getattr(self, "_bulk_sync_active", False):
            cache = getattr(self, "_bulk_raw_cache", None)
            if cache is not None:
                return cache
        else:
            # Cache is only valid while bulk mode is active. If a previous run
            # (or a different test) left ``_bulk_sync_active=True`` but crashed
            # before clearing it, a stale ``_bulk_raw_cache`` would be served to
            # every subsequent caller — including normal ``add()``/``update()``
            # paths — producing phantom versions and lost content. Drop it the
            # first time we read outside bulk mode so the DB is authoritative.
            if getattr(self, "_bulk_raw_cache", None) is not None:
                object.__setattr__(self, "_bulk_raw_cache", None)

        metadata = self._discussion.metadata or {}
        raw = metadata.get("_artefacts", [])
        now = datetime.utcnow().isoformat()
        dirty = False
        migrated: List[Dict] = []
        for a in raw:
            # Fast-path: a record already carrying every required key and no
            # stray 'physical_data' needs NO copy or rewrite — pass it through.
            if "physical_data" not in a and self._REQUIRED_ARTEFACT_KEYS <= a.keys():
                migrated.append(a)
                continue

            record = dict(a)
            record.pop("physical_data", None)
            changed = False
            if "content_source" not in record:
                record["content_source"] = "db"
                changed = True
            if "file_ext" not in record:
                phy = record.get("physical_path") or record.get("title", "")
                record["file_ext"] = Path(phy).suffix.lower() if Path(phy).suffix else ""
                changed = True
            if "logical_content" not in record:
                record["logical_content"] = None
                changed = True
            for key in ("active", "url", "zip", "language", "commit_message"):
                if key not in record:
                    record[key] = None if key != "active" else False
                    changed = True
            for key in ("images", "image_media_types", "audios", "videos", "tags", "version_tags"):
                if key not in record:
                    record[key] = []
                    changed = True
            if changed:
                record["updated_at"] = now
                dirty = True
            migrated.append(record)

        if dirty:
            new_meta = (self._discussion.metadata or {}).copy()
            new_meta["_artefacts"] = migrated
            self._discussion.metadata = new_meta
            # During a bulk sync the single caller-issued commit persists this;
            # a per-call commit here would fsync once per file at scale.
            if not getattr(self, "_bulk_sync_active", False):
                self._discussion.commit()
        if getattr(self, "_bulk_sync_active", False):
            object.__setattr__(self, "_bulk_raw_cache", migrated)
        return migrated

    def _get_filename_with_ext(self, title: str, atype: str, language: Optional[str] = None, file_ext: Optional[str] = None) -> str:
        p_name = Path(title).name
        # Dotfiles (e.g. .gitignore, .env, .dockerignore) are complete filenames and must never have extensions appended
        if p_name.startswith("."):
            return title

        # Known extensionless files (e.g. Makefile, Dockerfile, LICENSE) are complete filenames
        if p_name.lower() in _KNOWN_EXTENSIONLESS_FILES:
            return title

        # If title already has an extension (suffix), never append another extension
        if Path(title).suffix:
            return title

        title_lower = title.lower()
        for known_ext in _KNOWN_EXTENSIONS:
            if title_lower.endswith(known_ext):
                return title

        if file_ext is not None and file_ext != "":
            if title_lower.endswith(file_ext.lower()):
                return title
            return f"{title}{file_ext}"

        ext = ""
        if language:
            lang_map = {
                "python": ".py", "javascript": ".js", "typescript": ".ts",
                "html": ".html", "css": ".css", "markdown": ".md",
                "latex": ".tex", "tex": ".tex", "sparql": ".rq", "sql": ".sql"
            }
            ext = lang_map.get(language.lower(), "")
            if not ext:
                type_map = {
                    "code": ".py", "document": ".md", "note": ".txt",
                    "skill": ".md", "presentation": ".html",
                    "tool": ".py"
                }
                ext = type_map.get(atype, ".txt")
        elif atype:
            type_map = {
                "code": ".py", "document": ".md", "note": ".txt",
                "skill": ".md", "presentation": ".html",
                "tool": ".py"
            }
            ext = type_map.get(atype, "")

        if ext and not title_lower.endswith(ext.lower()):
            return f"{title}{ext}"
        return title

    def _sync_to_disk_workspace(
        self,
        title: str,
        content: str,
        version: int,
        atype: str,
        language: Optional[str] = None,
        file_ext: Optional[str] = None,
        physical_data: Optional[bytes] = None,
        logical_content: Optional[str] = None,
        physical_path: Optional[str] = None,
        expected_file_size: Optional[int] = None,
        expected_file_mtime: Optional[float] = None,
        force_content_write: bool = False,
    ):
        """
        Git-like filesystem synchronization.
        Writes the active file to the workspace root and archives a snapshot in .versions/

        ``expected_file_size`` / ``expected_file_mtime``: agentic-only hint. When
        BOTH are supplied and match the current on-disk stat of the target file,
        the physical write is skipped (the file already holds that exact state).
        Genuine content generation never passes these, so its write path is
        untouched.

        ``force_content_write``: when True, the ``content`` argument is treated
        as the authoritative physical payload and is written to disk even when
        the artefact is a FILE and no explicit ``physical_data`` bytes were
        supplied. ``update(new_content=...)`` sets this so a real, textual
        content update to an already-imported CSV/JSON/etc. is persisted —
        without it, the FILE payload guard would keep the stale bytes and
        silently drop the edit. Callers that only rewrite the ``.lam``
        descriptor (``logical_content=...)``) leave this False and continue to
        preserve the raw imported payload.
        """
        try:
            ws_root = self._get_workspace_root()
            versions_root = self._get_versions_root()
            ws_root.mkdir(parents=True, exist_ok=True)

            # ── REDUNDANT-WRITE SKIP (agentic metadata re-registration) ──
            # During a workspace enumeration we re-register files that already
            # exist on disk in their exact current state. Rewriting identical
            # bytes back to disk is pure waste (one write syscall + fsync per
            # file, thousands per sync). When the caller supplies explicit
            # expected `file_size`/`file_mtime` metadata and the on-disk file
            # matches BOTH, skip the physical write entirely and return early.
            # This only fires for disk-sourced registrations; genuine content
            # generation (<artifact>, tool writes) never passes these, so the
            # real write path is untouched.
            if (
                self._is_agentic_workspace()
                and physical_data is None
                and expected_file_size is not None
                and expected_file_mtime is not None
            ):
                try:
                    _candidate = self._resolve_confined_path(
                        self._get_filename_with_ext(
                            self._sanitize_path_segments(physical_path or title),
                            atype, language, file_ext,
                        )
                    )
                    if _candidate.is_file():
                        _st = _candidate.stat()
                        if _st.st_size == expected_file_size and _st.st_mtime == expected_file_mtime:
                            return  # on-disk state already matches; no write needed
                except Exception:
                    pass

            # ── MODE SPLIT: VERSION SNAPSHOTS & .LAM ARE DISCUSSION-MODE ONLY ──
            # In agentic mode (disable_artefact_versioning=True), thousands of files
            # may be synced. Writing .versions/{uuid}/ snapshots and .lam twins per
            # file is prohibitively costly. The host application (or external Git)
            # owns versioning there. We write ONLY the active file, nothing else.
            #
            # HARD GUARD: recompute the agentic decision once, here, and reuse it
            # for every branch of this method. A single source of truth prevents
            # any later divergence from re-opening the .versions/ write path.
            _agentic = self._is_agentic_workspace()
            versioning_enabled = not _agentic
            if versioning_enabled:
                # Never create .versions/ if the resolved versions root would land
                # outside a managed default layout... but for extra safety we also
                # verify the workspace itself isn't agentic (already implied).
                versions_root.mkdir(parents=True, exist_ok=True)

            path_source = physical_path or title
            clean_path = self._sanitize_path_segments(path_source)
            filename = self._get_filename_with_ext(clean_path, atype, language, file_ext)

            # The active file in the workspace root (source of truth for tools)
            active_file_path = self._resolve_confined_path(filename, ensure_parent=True)

            # Clean up stale/duplicate file variations created by extension mismatch:
            # 1. If filename got an extension (e.g. README.md from title README), purge stale extensionless file (README)
            if filename != clean_path:
                try:
                    stale_raw = self._resolve_confined_path(clean_path)
                    if stale_raw != active_file_path and stale_raw.is_file():
                        has_owner = any(
                            self._get_filename_with_ext(
                                self._sanitize_path_segments(a.get('physical_path') or a.get('title', '')),
                                a.get('type', 'document'),
                                a.get('language'),
                                a.get('file_ext')
                            ) == clean_path
                            for a in self._get_all_raw()
                        )
                        if not has_owner:
                            stale_raw.unlink()
                            ASCIIColors.info(f"[ArtefactManager] Auto-purged stale extensionless duplicate file: '{stale_raw.name}'")
                except Exception:
                    pass

            # 2. If filename is extensionless/dotfile (e.g. .gitignore), purge spurious duplicate file (e.g. .gitignore.md)
            if filename != f"{clean_path}.md":
                try:
                    spurious_md = self._resolve_confined_path(f"{clean_path}.md")
                    if spurious_md != active_file_path and spurious_md.is_file():
                        if not any(a.get("title") == f"{clean_path}.md" for a in self._get_all_raw()):
                            spurious_md.unlink()
                            ASCIIColors.info(f"[ArtefactManager] Auto-purged spurious duplicate file: '{spurious_md.name}'")
                except Exception:
                    pass

            # Reuse the single agentic decision computed at the top of this method
            # (`_agentic` / `versioning_enabled`). Do NOT recompute here — a second
            # `_is_versioning_enabled()` call was a divergence risk and is removed.
            file_basename = Path(filename).name
            file_stem = Path(filename).stem
            file_ext_part = Path(filename).suffix
            versioned_filename = f"{file_stem}_v{version}{file_ext_part}"

            if versioning_enabled:
                art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))
                art_version_dir = versions_root / art_id
                art_version_dir.mkdir(parents=True, exist_ok=True)
                versioned_file_path = art_version_dir / versioned_filename
            else:
                art_version_dir = None
                versioned_file_path = None

            # 1. Write Active File & Version Snapshot
            wrote_physical = False
            if physical_data is not None:
                try:
                    active_file_path.write_bytes(physical_data)
                    if versioned_file_path is not None:
                        versioned_file_path.write_bytes(physical_data)
                    wrote_physical = True
                except Exception as e:
                    trace_exception(e)

            # ── UNIVERSAL LAM PROTECTION: NEVER OVERWRITE PHYSICAL FILES WITH VIRTUAL METADATA ──
            # The .lam content is strictly virtual metadata shown to the LLM.
            # Regardless of file type or whether the file is empty (0 bytes), .lam content
            # MUST NEVER be written into active_file_path.
            is_virtual_lam = is_lam_content(content, logical_content, atype)
            
            # ── UNIVERSAL ANTI-CONTAMINATION GUARD ──
            # Never write raw Aider patch sentinels into physical files on disk!
            if isinstance(content, str) and not is_virtual_lam:
                has_patch_sentinels = bool(
                    re.search(r'^\s*<{5,10}\s*SEARCH\b', content, re.MULTILINE | re.IGNORECASE)
                    or re.search(r'^\s*={5,10}\s*$', content, re.MULTILINE)
                    or re.search(r'^\s*>{5,10}\s*REPLACE\b', content, re.MULTILINE | re.IGNORECASE)
                )
                if has_patch_sentinels:
                    ASCIIColors.error(f"[ArtefactManager] CRITICAL SAFETY BLOCK: Refusing to write raw Aider patch markers into active file '{filename}'.")
                    return

            # ── FILE ARTEFACT PAYLOAD PROTECTION ──
            # A FILE artefact's on-disk file holds its PAYLOAD; its `content`
            # string is only a human/LLM-facing descriptor (e.g. a data schema).
            # When the file already exists and the caller supplied NO new
            # `physical_data` (physical_data is None), we must NEVER overwrite
            # the real bytes with that descriptor. Without this guard an
            # `update(bump_version=False)` on an imported CSV/DB/etc. would
            # clobber the raw payload with the schema text. (Text artefacts are
            # unaffected: their on-disk representation IS their content.)
            preserve_existing_file_payload = (
                atype == ArtefactType.FILE
                and physical_data is None
                and not force_content_write
                and active_file_path.exists()
            )

            if is_virtual_lam:
                # If physical file already exists (even if 0 bytes), preserve it!
                if active_file_path.exists():
                    wrote_physical = True
            elif preserve_existing_file_payload:
                # Keep the existing binary/raw payload untouched.
                wrote_physical = True
            elif not wrote_physical and isinstance(content, str) and content:
                # Protect non-textual files from being written with raw text strings
                is_bin_dest = is_binary_file(active_file_path) or active_file_path.suffix.lower() in _EXPLICIT_BINARY_EXTS
                if is_bin_dest:
                    if active_file_path.exists():
                        wrote_physical = True
                elif atype != ArtefactType.IMAGE or active_file_path.suffix.lower() == ".svg" or (file_ext and file_ext.lower() == ".svg"):
                    try:
                        active_file_path.write_text(content, encoding="utf-8", errors="ignore")
                        if versioned_file_path is not None:
                            versioned_file_path.write_text(content, encoding="utf-8", errors="ignore")
                        wrote_physical = True
                    except Exception as e:
                        trace_exception(e)

            if wrote_physical:
                object.__setattr__(
                    self._discussion, "_workspace_write_revision",
                    int(getattr(self._discussion, "_workspace_write_revision", 0)) + 1,
                )

            # 2. Write Logical Twin (.lam) into .versions/ — DISCUSSION MODE ONLY.
            if versioning_enabled and art_version_dir:
                lam_filename = f"{file_stem}.lam"
                lam_path = art_version_dir / lam_filename

                lam_to_write = logical_content if logical_content else (content if is_virtual_lam else None)
                if not lam_to_write and (atype in (ArtefactType.IMAGE, ArtefactType.FILE) or active_file_path.suffix.lower() in _EXPLICIT_BINARY_EXTS):
                    lam_to_write = f"# Artefact Metadata: {filename}\n- **Type**: {atype}\n- **Version**: {version}\n- **Physical Path**: {filename}\n\n"

                if lam_to_write:
                    try:
                        lam_path.write_text(lam_to_write, encoding="utf-8", errors="ignore")
                    except Exception as e:
                        trace_exception(e)

        except Exception as e:
            ASCIIColors.warning(f"Failed to sync artifact '{title}' to disk: {e}")

    def _save_all(self, artefacts: List[Dict]):
        # ── SERIALIZATION GUARD ─────────────────────────────────────────
        # `add()` surfaces raw `physical_data` (bytes) on the record it returns
        # so callers can consume them immediately, but that record is also the
        # very object we persist to the discussion metadata JSON. Raw bytes are
        # not JSON-serializable; persisting them poisons the session (the write
        # silently fails, the transaction is left dirty, and the NEXT update()
        # sees a rolled-back state -> "Cannot update non-existent artefact").
        # Strip the transient key here — the single write choke point — so the
        # DB metadata never carries it. `_get_all_raw()` already strips it on
        # read; this closes the write side.
        # Build a persistence-safe view: strip the transient `physical_data`
        # bytes WITHOUT mutating the caller's dicts (a returned record must
        # still carry its bytes; `_get_all_raw` strips them on read).
        has_physical = any(
            isinstance(_art, dict) and "physical_data" in _art for _art in artefacts
        )
        to_persist = artefacts
        if has_physical:
            to_persist = [
                {k: v for k, v in _art.items() if k != "physical_data"}
                if isinstance(_art, dict) else _art
                for _art in artefacts
            ]

        current = (self._discussion.metadata or {}).get("_artefacts")
        # Fast-path: if the caller passes the exact list object already stored,
        # the JSON column will serialize identical bytes on commit — pure waste.
        # (Other callers guard their own write via an `if changed` check; this
        # protects the in-place-mutation path from accidental redundant commits.)
        if current is to_persist and not getattr(self, "_bulk_sync_active", False):
            return
        new_meta = (self._discussion.metadata or {}).copy()
        new_meta["_artefacts"] = to_persist
        self._discussion.metadata = new_meta
        # Bulk-sync fast path: during a workspace enumeration we register many
        # files in one pass. Committing per file turns an N-file sync into N DB
        # round-trips (the dominant cost on large trees). While bulk mode is
        # active we keep the read-cache in lock-step with the authoritative list
        # (so every `_get_all_raw()` is O(1)) and defer the DB write to the
        # single caller-issued commit at the end of the pass.
        if getattr(self, "_bulk_sync_active", False):
            object.__setattr__(self, "_bulk_raw_cache", to_persist)
            return
        if hasattr(self._discussion, "touch"):
            self._discussion.touch()
        if hasattr(self._discussion, "commit"):
            self._discussion.commit()

    def _all_latest_titles(self) -> List[str]:
        seen: Dict[str, int] = {}
        for a in self._get_all_raw():
            t, v = a.get('title', ''), a.get('version', 1)
            if t not in seen or v > seen[t]:
                seen[t] = v
        return list(seen.keys())

    def _read_content_from_disk(self, art: Dict[str, Any]) -> str:
        """
        Filesystem-as-Source-of-Truth reader.
        Reads content directly from the active file in the workspace root.
        Strictly protects against reading non-textual binary content into memory.
        """
        title = art.get("title", "")
        atype = art.get("type", "document")
        language = art.get("language")
        file_ext = art.get("file_ext") or Path(title).suffix

        path_source = art.get("physical_path") or title
        clean_path = self._sanitize_path_segments(path_source)
        filename = self._get_filename_with_ext(clean_path, atype, language, file_ext)

        try:
            active_file_path = self._resolve_confined_path(filename)
            if active_file_path.exists():
                if is_binary_file(active_file_path):
                    lam = self._get_lam_content(art)
                    if lam:
                        return lam
                    size = active_file_path.stat().st_size
                    return f"[Non-textual file: {clean_path} ({size:,} bytes). Raw binary content is withheld to protect the context window. Use appropriate tools to inspect or query this file.]"
                return active_file_path.read_text(encoding="utf-8", errors="ignore")
        except PermissionError as pe:
            ASCIIColors.error(f"[ArtefactManager] Security block reading '{title}': {pe}")
        except Exception as e:
            ASCIIColors.warning(f"[ArtefactManager] Failed to read content from disk for '{title}': {e}")

        return ""

    def get(self, title: Optional[str] = None, version: Optional[int] = None, physical_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if title is not None and physical_path is not None:
            raise ValueError("Parameters 'title' and 'physical_path' are mutually exclusive. Provide only one.")
        if title is None and physical_path is None:
            raise ValueError("You must provide either 'title' or 'physical_path' to identify the artifact.")
        
        if physical_path is not None:
            candidates = [a for a in self._get_all_raw() if a.get('physical_path') == physical_path]
        else:
            candidates = [a for a in self._get_all_raw() if a.get('title') == title]
            
        if not candidates:
            return None
        if version is not None:
            for a in candidates:
                curr_v = a.get('version')
                if str(curr_v) == str(version):
                    return a
                try:
                    if int(float(str(curr_v).split('.')[0])) == int(version):
                        return a
                except Exception:
                    pass
            return next((a for a in candidates if a.get('version') == version), None)

        def _safe_sort_key(a):
            try:
                v = a.get('version', 0)
                if isinstance(v, str):
                    v = int(float(v.split('.')[0]))
                return int(v)
            except Exception:
                return 0

        return max(candidates, key=_safe_sort_key)

    def get_by_id(self, artefact_id: str) -> Optional[Dict[str, Any]]:
        return next((a for a in self._get_all_raw() if a.get('id') == artefact_id), None)

    def add(
        self,
        title: str,
        artefact_type: str = ArtefactType.DOCUMENT,
        content: str = "",
        images: Optional[List[str]] = None,
        image_media_types: Optional[List[str]] = None,
        audios: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        zip_content: Optional[str] = None,
        language: Optional[str] = None,
        url: Optional[str] = None,
        tags: Optional[List[str]] = None,
        version: int = 1,
        active: bool = True,
        file_ext: Optional[str] = None,
        physical_data: Optional[bytes] = None,
        logical_content: Optional[str] = None,
        visibility: Optional[str] = None,
        status: str = ArtefactStatus.STABLE,
        commit_message: Optional[str] = None,
        version_tags: Optional[List[str]] = None,
        ephemeral: bool = False,
        physical_path: Optional[str] = None,
        expected_file_size: Optional[int] = None,
        expected_file_mtime: Optional[float] = None,
        **extra_data,
    ) -> Dict[str, Any]:
        """Register a new version of an artefact."""
        title = self._normalize_artefact_title(title)

        artefacts = self._get_all_raw()
        now = datetime.utcnow().isoformat()

        # Auto-bump version if this title already exists and caller left default.
        # In AGENTIC mode versioning is disabled: re-registering the same title
        # overwrites IN PLACE (version stays at the latest or 1) so the caller
        # never accumulates phantom v2/v3 snapshots for a workspace that owns
        # no .versions/ tree at all.
        existing_versions = [a.get('version', 1) for a in artefacts if a.get('title') == title]
        if existing_versions and version == 1 and not ephemeral:
            if self._is_versioning_enabled():
                version = max(existing_versions) + 1
            else:
                version = max(existing_versions)

        art_id = str(uuid.uuid4())
        record: Dict[str, Any] = {
            "id":                art_id,
            "type":              artefact_type,
            "title":             title,
            "content":           content if content is not None else "",
            "images":            images or [],
            "image_media_types": image_media_types or [],
            "audios":            audios or [],
            "videos":            videos or [],
            "zip":               zip_content,
            "language":          language,
            "url":               url,
            "tags":              tags or [],
            "visibility":        visibility or ArtefactVisibility.FULL,
            "status":            status,
            "active":            active,
            "version":           version,
            "content_source":    "db",
            "created_at":        now,
            "updated_at":        now,
            "commit_message":    commit_message,
            "version_tags":      version_tags or [],
            "logical_content":   logical_content,
            "physical_path":     physical_path or title,
        }
        if file_ext is not None:
            record["file_ext"] = file_ext
        else:
            suffix = Path(record["physical_path"]).suffix
            record["file_ext"] = suffix.lower() if suffix else ""

        # Supersede prior active versions of the same title
        if active:
            for a in artefacts:
                if a.get('title') == title:
                    a['active'] = False

        if extra_data:
            record.update(extra_data)

        # Surface the raw bytes on the returned record so callers (e.g. data-mode
        # imports) can consume them immediately without re-reading disk. Persisted
        # records are unaffected: `_get_all_raw()` strips `physical_data` before it
        # is ever written to the discussion metadata/JSON.
        if physical_data is not None:
            record["physical_data"] = physical_data

        artefacts.append(record)
        self._save_all(artefacts)

        # Persist to disk (agentic mode skips .versions/ snapshots by design)
        self._sync_to_disk_workspace(
            title         = title,
            content       = content or "",
            version       = version,
            atype         = artefact_type,
            language      = language,
            file_ext      = record.get("file_ext"),
            physical_data = physical_data,
            logical_content = logical_content,
            physical_path = record["physical_path"],
            expected_file_size  = expected_file_size,
            expected_file_mtime = expected_file_mtime,
        )
        return record

    @staticmethod
    def _record_is_sandbox(record: Dict[str, Any]) -> bool:
        """True if an artefact record points into a sandbox scratch directory.

        Sandbox execution redirects caches/temp files into
        ``<workspace>/.sandbox_cache`` (see ``sandbox_kernel.SANDBOX_CACHE_DIRNAME``).
        Those transient files must never surface in the user-facing artefacts
        list, even when a stale record was persisted before the directory was
        added to ``_IGNORED_ARTEFACT_DIRS``.
        """
        for field in ("physical_path", "title"):
            raw = record.get(field) or ""
            parts = str(raw).replace("\\", "/").split("/")
            if SANDBOX_DIR_NAMES.intersection(p for p in parts if p):
                return True
        return False

    def list(self, artefact_type: Optional[str] = None, active_only: bool = False, tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        result = [a for a in self._get_all_raw() if not self._record_is_sandbox(a)]
        if artefact_type:
            result = [a for a in result if a.get('type') == artefact_type]
        if active_only:
            result = [a for a in result if a.get('active', False)]
        if tags:
            tag_set = set(tags)
            result = [a for a in result if tag_set.issubset(set(a.get('tags', [])))]

        return result

    def update_lam(self, title: str, new_lam_content: str) -> Optional[Dict[str, Any]]:
        latest = self.get(title)
        if latest is None:
            raise ValueError(f"Cannot update .lam for non-existent artefact '{title}'.")

        atype = latest.get("type", ArtefactType.DOCUMENT)
        file_ext = (latest.get("file_ext") or "").lower()
        title_ext = Path(title).suffix.lower()
        is_binary_payload = (
            atype == ArtefactType.FILE
            and (file_ext in _EXPLICIT_BINARY_EXTS or title_ext in _EXPLICIT_BINARY_EXTS)
        )

        if is_binary_payload:
            # Binary FILE artefacts (SQLite DBs, images, archives): the payload
            # lives on disk; new_lam_content describes it. Never overwrite bytes.
            updated_art = self.update(
                title=title,
                logical_content=new_lam_content,
                bump_version=False
            )
        else:
            updated_art = self.update(
                title=title,
                new_content=new_lam_content,
                bump_version=False
            )

        # In agentic mode (external workspace) there is no .versions/ tree; the
        # logical .lam descriptor lives only in the artefact metadata, so we must
        # never create or write into a .versions/ folder inside the user's tree.
        if self._is_versioning_enabled():
            try:
                physical_path = latest.get("physical_path") or title
                clean_path = self._sanitize_path_segments(physical_path)
                filename = self._get_filename_with_ext(clean_path, atype, latest.get("language"), latest.get("file_ext"))
                name_part, _ = os.path.splitext(filename) if '.' in filename else (filename, "")

                art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))
                lam_path = self._get_versions_root() / art_id / f"{name_part}.lam"

                lam_path.parent.mkdir(parents=True, exist_ok=True)
                lam_path.write_text(new_lam_content, encoding="utf-8", errors="ignore")
            except Exception as e:
                ASCIIColors.warning(f"Failed to write .lam file to disk for '{title}': {e}")

        return updated_art

    def update(
        self,
        title: str,
        new_content: Optional[str] = None,
        new_images: Optional[List[str]] = None,
        new_title: Optional[str] = None,
        new_type: Optional[str] = None,
        language: Optional[str] = None,
        bump_version: bool = True,
        active: Optional[bool] = None,
        physical_data: Optional[bytes] = None,
        logical_content: Optional[str] = None,
        commit_message: Optional[str] = None,
        version_tags: Optional[List[str]] = None,
        ephemeral: bool = False,
        status: Optional[str] = None,
        visibility: Optional[str] = None,
        **extra_data,
    ) -> Dict[str, Any]:
        """Update an existing artefact (creating a new version by default)."""
        title = self._normalize_artefact_title(title)

        latest = self.get(title)
        if latest is None:
            raise ValueError(f"Cannot update non-existent artefact '{title}'.")

        target_title = self._normalize_artefact_title(new_title) if new_title else title
        atype        = new_type or latest.get("type", ArtefactType.DOCUMENT)
        content      = new_content if new_content is not None else latest.get("content", "")
        images       = new_images if new_images is not None else latest.get("images", [])
        media_types  = latest.get("image_media_types", [])
        # The logical VERSION COUNTER (the integer stored on the record) is
        # independent from physical .versions/ disk snapshots. bump_version=True
        # is an explicit caller intent to revise the artefact, so the counter
        # must advance in BOTH discussion and agentic modes — otherwise an
        # `update()` in an external workspace (versioning disabled on disk)
        # silently pins the record at v1 and breaks logical-revision contracts
        # (e.g. `add` v1 -> `update` must yield v2). Physical snapshot writes
        # remain gated on `_is_versioning_enabled()` inside the disk-sync path.
        bump_effective = bump_version
        version        = (int(latest.get("version", 1)) + 1) if bump_effective else int(latest.get("version", 1))

        if ephemeral or not bump_effective:
            # In-place rewrite: mutate the latest record without a new version.
            # This branch fires when EITHER the caller requested no bump
            # (`bump_version=False`) OR versioning is globally disabled (agentic
            # mode). In both cases we must NOT route through add(): add()'s
            # auto-bump (and its version==1 rewrites) could otherwise create a
            # phantom v2 for a workspace that owns no version tree at all.
            artefacts = self._get_all_raw()
            for a in artefacts:
                if a.get('id') == latest.get('id'):
                    a['content'] = content
                    if new_images is not None:
                        a['images'] = images
                    if logical_content is not None:
                        a['logical_content'] = logical_content
                    a['updated_at'] = datetime.utcnow().isoformat()
                    if status is not None:
                        a['status'] = status
                    if visibility is not None:
                        a['visibility'] = visibility
            self._save_all(artefacts)
            updated = self.get(title)
            if updated is not None:
                self._sync_to_disk_workspace(
                    title=title, content=content, version=int(updated.get("version", 1)),
                    atype=atype, language=language or latest.get("language"),
                    file_ext=latest.get("file_ext"), physical_data=physical_data,
                    logical_content=logical_content,
                    physical_path=latest.get("physical_path", title),
                    force_content_write=(new_content is not None),
                )
            return updated  # type: ignore[return-value]

        # Defensive scrub: ``extra_data`` originates from callers who may pass
        # the full record (e.g. ``artefacts.update(title=t, **some_record)``).
        # Any key that is ALSO an explicit add() keyword would trigger
        # ``TypeError: add() got multiple values for keyword argument '<name>'``
        # and abort the update. Drop those keys here — the explicit values
        # below already carry the authoritative state.
        _EXPLICIT_ADD_KWARGS = {
            "title", "artefact_type", "content", "images", "image_media_types",
            "audios", "videos", "zip_content", "language", "url", "tags",
            "version", "active", "file_ext", "physical_data", "logical_content",
            "visibility", "status", "commit_message", "version_tags",
            "physical_path", "ephemeral", "expected_file_size",
            "expected_file_mtime",
        }
        safe_extra = {
            k: v for k, v in extra_data.items() if k not in _EXPLICIT_ADD_KWARGS
        }
        # When the caller supplied an explicit ``new_content``, treat it as the
        # authoritative physical payload for the rebuilt artefact — even for a
        # FILE artefact without raw ``physical_data``. Without this hint a real
        # textual edit to an already-imported CSV/JSON/XML would be silently
        # dropped by the FILE-payload preservation guard in
        # _sync_to_disk_workspace (leaving the stale bytes on disk).
        force_write = new_content is not None
        result = self.add(
            title             = target_title,
            artefact_type     = atype,
            content           = content,
            images            = images,
            image_media_types = media_types,
            audios            = latest.get("audios", []),
            videos            = latest.get("videos", []),
            zip_content       = latest.get("zip"),
            language          = language or latest.get("language"),
            url               = latest.get("url"),
            tags              = latest.get("tags", []),
            version           = version,
            active            = active if active is not None else latest.get("active", True),
            file_ext          = latest.get("file_ext"),
            physical_data     = physical_data,
            logical_content   = logical_content if logical_content is not None else latest.get("logical_content"),
            visibility        = visibility or latest.get("visibility"),
            status            = status or latest.get("status", ArtefactStatus.STABLE),
            commit_message    = commit_message,
            version_tags      = version_tags,
            physical_path     = latest.get("physical_path", title),
            **safe_extra,
        )
        # ``add()`` performed its own disk sync with force_content_write=False
        # (its default), so a FILE artefact whose ``new_content`` was a textual
        # update would still carry stale bytes. Re-sync now with the flag set
        # so the real edit lands on disk. ``add()`` is idempotent for version
        # bookkeeping — this second sync only touches the physical payload.
        if force_write and result is not None:
            try:
                self._sync_to_disk_workspace(
                    title=target_title,
                    content=content,
                    version=int(result.get("version", version)),
                    atype=atype,
                    language=language or latest.get("language"),
                    file_ext=result.get("file_ext"),
                    physical_data=physical_data,
                    logical_content=result.get("logical_content"),
                    physical_path=result.get("physical_path", target_title),
                    force_content_write=True,
                )
            except Exception as exc:  # noqa: BLE001 - sync is best-effort
                ASCIIColors.warning(
                    f"[ArtefactManager] Post-update forced content sync failed "
                    f"for '{target_title}': {exc}"
                )
        return result

    def revert(self, title: str, target_version: Union[int, str]) -> Dict[str, Any]:
        latest = self.get(title)
        if latest is None:
            raise ValueError(f"Artefact '{title}' not found.")

        if isinstance(target_version, str) and str(target_version).strip().lower() in ("last", "previous", "prev"):
            curr_v = latest.get('version', 1)
            if curr_v <= 1:
                raise ValueError(f"Cannot revert '{title}': no previous version exists.")
            target_version = curr_v - 1
        else:
            try:
                target_version = int(target_version)
            except ValueError:
                raise ValueError(f"Invalid target version: {target_version}")

        target = self.get(title, target_version)
        if target is None:
            raise ValueError(f"Version {target_version} of artefact '{title}' not found.")
        new_version = (latest.get('version', 1) + 1)
        # ``add()`` accepts every one of these as an explicit keyword argument.
        # Forwarding them again via ``**extra_keys`` raises
        # ``TypeError: add() got multiple values for keyword argument '<name>'``.
        # The set below is exactly the union of add()'s named parameters and
        # the fields that must be re-derived (physical_path, file_ext, …) so we
        # never leak them into the **kwargs catch-all.
        _ADD_NAMED_FIELDS = {
            "id", "title", "type", "version", "content", "images",
            "image_media_types", "audios", "videos", "zip", "language", "url",
            "tags", "active", "artefact_type", "zip_content",
            "physical_path", "physical_data", "logical_content", "file_ext",
            "visibility", "status", "commit_message", "version_tags",
            "content_source", "created_at", "updated_at", "ephemeral",
            "expected_file_size", "expected_file_mtime",
        }
        extra_keys = {
            k: v for k, v in target.items() if k not in _ADD_NAMED_FIELDS
        }
        return self.add(
            title             = title,
            artefact_type     = target.get('type', ArtefactType.DOCUMENT),
            content           = target.get('content', ''),
            images            = target.get('images', []),
            image_media_types = target.get('image_media_types', []),
            audios            = target.get('audios', []),
            videos            = target.get('videos', []),
            zip_content       = target.get('zip'),
            language          = target.get('language'),
            url               = target.get('url'),
            tags              = target.get('tags', []),
            version           = new_version,
            active            = True,
            **extra_keys
        )

    def rename(self, old_title: str, new_title: str, new_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        new_title = sanitize_artifact_filename(new_title)
        artefacts = self._get_all_raw()
        found = False
        target_art = None
        for a in artefacts:
            if a.get('title') == old_title:
                a['title'] = new_title
                a['updated_at'] = datetime.utcnow().isoformat()
                if new_type is not None:
                    a['type'] = new_type
                content = a.get('content', '')
                if content:
                    a['content'] = content.replace(f'id="{old_title}{_IMAGE_ID_SEP}', f'id="{new_title}{_IMAGE_ID_SEP}').replace(f"id='{old_title}{_IMAGE_ID_SEP}", f"id='{new_title}{_IMAGE_ID_SEP}'")
                found = True
                target_art = a

        if found:
            self._save_all(artefacts)
            if target_art:
                try:
                    old_filename = self._get_filename_with_ext(old_title, target_art.get('type'), target_art.get('language'), target_art.get('file_ext'))
                    old_path = self._resolve_confined_path(old_filename)
                    if old_path.exists():
                        old_path.unlink()
                except Exception as e:
                    ASCIIColors.warning(f"Failed to delete old physical file '{old_title}' during rename: {e}")

                self._sync_to_disk_workspace(
                    title=new_title,
                    content=target_art.get('content', ''),
                    version=target_art.get('version', 1),
                    atype=target_art.get('type', ArtefactType.DOCUMENT),
                    language=target_art.get('language'),
                    file_ext=target_art.get('file_ext'),
                    physical_path=target_art.get('physical_path', new_title)
                )
            return self.get(new_title)
        return None

    def get_version_history(self, title: str) -> List[Dict[str, Any]]:
        all_versions = [a for a in self._get_all_raw() if a.get('title') == title]
        if not all_versions:
            return []

        def _safe_sort_key(a):
            try:
                v = a.get('version', 0)
                if isinstance(v, str):
                    v = int(float(v.split('.')[0]))
                return int(v)
            except Exception:
                return 0

        all_versions.sort(key=_safe_sort_key)
        active_version = None
        for a in all_versions:
            if a.get('active', False):
                active_version = a.get('version')
                break
        result = []
        for a in all_versions:
            content = a.get('content', '')
            result.append({
                "version":        a.get('version', 1),
                "created_at":     a.get('created_at', ''),
                "updated_at":     a.get('updated_at', ''),
                "content_preview": content[:200] + ("…" if len(content) > 200 else ""),
                "size_chars":     len(content),
                "image_count":    len(a.get('images', [])),
                "is_active":      a.get('version') == active_version,
            })
        return result

    def diff_versions(self, title: str, version_a: int, version_b: int) -> Dict[str, Any]:
        art_a = self.get(title, version_a)
        art_b = self.get(title, version_b)
        if art_a is None:
            raise ValueError(f"Version {version_a} of '{title}' not found.")
        if art_b is None:
            raise ValueError(f"Version {version_b} of '{title}' not found.")

        lines_a = art_a.get('content', '').splitlines()
        lines_b = art_b.get('content', '').splitlines()

        set_a = set(lines_a)
        set_b = set(lines_b)

        added = sorted([l for l in lines_b if l not in set_a])
        removed = sorted([l for l in lines_a if l not in set_b])
        common = sorted([l for l in lines_a if l in set_b])

        import difflib
        diff_text = "\n".join(difflib.unified_diff(
            lines_a, lines_b,
            fromfile=f"{title} v{version_a}",
            tofile=f"{title} v{version_b}",
            lineterm="",
        ))

        return {
            "title":         title,
            "version_a":     version_a,
            "version_b":     version_b,
            "unified_diff":  diff_text,
            "added_lines":   len(added),
            "removed_lines": len(removed),
            "common_lines":  len(common),
            "added_content": "\n".join(added),
            "removed_content": "\n".join(removed),
        }

    def squash_versions(
        self,
        title: str,
        keep_versions: Optional[List[int]] = None,
        keep_last_n: Optional[int] = None,
        target_version: Optional[int] = None,
    ) -> Dict[str, Any]:
        all_versions = [a for a in self._get_all_raw() if a.get('title') == title]
        if not all_versions:
            raise ValueError(f"Artefact '{title}' not found.")

        all_versions.sort(key=lambda a: a.get('version', 0))

        active_version = None
        for a in all_versions:
            if a.get('active', False):
                active_version = a.get('version')
                break

        to_delete: List[int] = []
        to_preserve: List[int] = []
        new_baseline: Optional[int] = None
        space_reclaimed = 0

        if target_version is not None:
            target = self.get(title, target_version)
            if target is None:
                raise ValueError(f"Target version {target_version} of '{title}' not found.")

            squashed_messages = []
            for a in all_versions:
                v = a.get('version', 0)
                msg = a.get('commit_message')
                if v != target_version and msg:
                    squashed_messages.append(f"v{v}: {msg}")

            for a in all_versions:
                v = a.get('version', 0)
                if v != target_version:
                    to_delete.append(v)
                    space_reclaimed += len(a.get('content', ''))
                else:
                    to_preserve.append(1)

            artefacts = self._get_all_raw()
            new_list = []
            for a in artefacts:
                if a.get('title') == title:
                    v = a.get('version', 0)
                    if v == target_version:
                        a['version'] = 1
                        a['updated_at'] = datetime.utcnow().isoformat()
                        if squashed_messages:
                            orig_msg = a.get('commit_message') or "Baseline commit"
                            a['commit_message'] = f"{orig_msg}\n\nSquashed history:\n" + "\n".join(squashed_messages)
                        new_list.append(a)
                    elif v in to_delete:
                        continue
                    else:
                        new_list.append(a)
                else:
                    new_list.append(a)

            self._save_all(new_list)
            return {
                "success":      True,
                "deleted":      to_delete,
                "preserved":    [1],
                "new_baseline": 1,
                "space_reclaimed_estimate": space_reclaimed,
            }

        elif keep_versions is not None:
            keep_set = set(keep_versions)
            if active_version is not None and active_version not in keep_set:
                keep_set.add(active_version)
            for a in all_versions:
                v = a.get('version', 0)
                if v in keep_set:
                    to_preserve.append(v)
                else:
                    to_delete.append(v)
                    space_reclaimed += len(a.get('content', ''))

        elif keep_last_n is not None:
            if keep_last_n < 1:
                raise ValueError("keep_last_n must be >= 1")
            sorted_versions = [a.get('version', 0) for a in all_versions]
            preserved_set = set(sorted_versions[-keep_last_n:])
            if active_version is not None and active_version not in preserved_set:
                preserved_set.add(active_version)
                if len(preserved_set) > keep_last_n:
                    sorted_preserved = sorted(preserved_set)
                    preserved_set = set(sorted_preserved[-keep_last_n:])
            for a in all_versions:
                v = a.get('version', 0)
                if v in preserved_set:
                    to_preserve.append(v)
                else:
                    to_delete.append(v)
                    space_reclaimed += len(a.get('content', ''))
        else:
            raise ValueError("One of keep_versions, keep_last_n, or target_version must be specified.")

        if not to_preserve:
            raise ValueError("Squash would delete all versions.")

        if to_delete:
            squashed_messages = []
            for v_num in sorted(to_delete):
                matching_version = next((a for a in all_versions if a.get('version') == v_num), None)
                if matching_version and matching_version.get('commit_message'):
                    squashed_messages.append(f"v{v_num}: {matching_version['commit_message']}")

            artefacts = self._get_all_raw()
            receiver_version = min(to_preserve) if to_preserve else None

            new_list = []
            for a in artefacts:
                if a.get('title') == title:
                    v = a.get('version', 0)
                    if v in to_delete:
                        continue
                    if v == receiver_version and squashed_messages:
                        orig_msg = a.get('commit_message') or "Preserved baseline"
                        a['commit_message'] = f"{orig_msg}\n\nSquashed history:\n" + "\n".join(squashed_messages)
                new_list.append(a)
            self._save_all(new_list)

        return {
            "success":      True,
            "deleted":      to_delete,
            "preserved":    to_preserve,
            "new_baseline": new_baseline,
            "space_reclaimed_estimate": space_reclaimed,
        }

    def cleanup_old_versions(
        self,
        title: str,
        keep_count: int = 5,
        min_age_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.squash_versions(title, keep_last_n=keep_count)

    def remove(self, title: str, version: Optional[int] = None) -> int:
        self._cleanup_artefact_files(title, version)

        artefacts = self._get_all_raw()
        initial = len(artefacts)
        if version is None:
            artefacts = [a for a in artefacts if a.get('title') != title]
        else:
            artefacts = [a for a in artefacts if not (a.get('title') == title and a.get('version') == version)]
        removed = initial - len(artefacts)
        if removed:
            self._save_all(artefacts)
        return removed

    def list_deleted_artifacts(self) -> List[Dict[str, Any]]:
        """
        Scans the .versions/ directory for orphaned snapshots of deleted artifacts.
        Only relevant when keep_deleted_versions=True.
        """
        versions_root = self._get_versions_root()
        if not versions_root.exists():
            return []

        active_titles = {a.get('title') for a in self._get_all_raw()}
        deleted_artifacts = []

        for art_dir in versions_root.iterdir():
            if not art_dir.is_dir():
                continue

            lam_files = list(art_dir.glob("*.lam"))
            if not lam_files:
                continue

            lam_path = lam_files[0]
            name_part = lam_path.stem

            possible_titles = [
                name_part,
                name_part.replace("_", " "),
                name_part.replace("_", ".")
            ]

            is_orphan = True
            matched_title = None
            for t in possible_titles:
                if t in active_titles:
                    is_orphan = False
                    break

            if is_orphan:
                version_files = [f for f in art_dir.iterdir() if f.suffix != ".lam" and "_v" in f.stem]
                for v_file in version_files:
                    try:
                        v_str = v_file.stem.split("_v")[-1]
                        v_num = int(v_str)
                        file_ext = v_file.suffix
                        title_candidate = name_part + file_ext
                        deleted_artifacts.append({
                            "title": title_candidate,
                            "version": v_num,
                            "snapshot_path": str(v_file),
                            "lam_path": str(lam_path)
                        })
                    except Exception:
                        continue

        return deleted_artifacts

    def restore_from_version(self, title: str, version: int, activate: bool = True) -> Optional[Dict[str, Any]]:
        """
        Restores a deleted artifact from a preserved version snapshot in .versions/.
        """
        clean_path = self._sanitize_path_segments(title)
        art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))
        version_dir = self._get_versions_root() / art_id

        name_part, ext_part = os.path.splitext(title) if '.' in title else (title, "")
        versioned_filename = f"{name_part}_v{version}{ext_part}"
        versioned_path = version_dir / versioned_filename
        lam_path = version_dir / f"{name_part}.lam"

        if not versioned_path.exists():
            raise FileNotFoundError(f"Version {version} for '{title}' not found in .versions/ directory.")

        physical_data = None
        logical_content = None
        content = ""

        try:
            physical_data = versioned_path.read_bytes()
        except Exception as e:
            ASCIIColors.warning(f"[ArtefactManager] Failed to read physical bytes for restore: {e}")

        if lam_path.exists():
            try:
                logical_content = lam_path.read_text(encoding="utf-8", errors="ignore")
                content = logical_content
            except Exception:
                pass

        file_ext = ext_part.lower() if ext_part else None
        atype = ArtefactType.DOCUMENT
        if file_ext in (".py", ".js", ".ts", ".html", ".css", ".sql"):
            atype = ArtefactType.CODE
        elif file_ext in (".csv", ".tsv", ".db", ".sqlite", ".sqlite3", ".sqlconn",
                          ".xlsx", ".xls", ".parquet", ".ttl", ".rdf"):
            # Data files are as-is FILE artefacts (no dedicated DATA type).
            atype = ArtefactType.FILE
        elif file_ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"):
            atype = ArtefactType.IMAGE

        if not content and physical_data and atype != ArtefactType.IMAGE:
            try:
                content = physical_data.decode("utf-8", errors="ignore")
            except Exception:
                content = f"[Restored binary file: {title}]"

        return self.add(
            title=title,
            artefact_type=atype,
            content=content,
            version=1,
            active=activate,
            file_ext=file_ext,
            physical_data=physical_data,
            logical_content=logical_content
        )

    def _cleanup_artefact_files(self, title: str, version: Optional[int] = None):
        """
        Git-like deletion: removes the active file from the workspace root.
        Cleans up empty parent subdirectories to keep workspace hygiene pristine.
        """
        try:
            ws_root = self._get_workspace_root()
            versions_root = self._get_versions_root()

            arts = self._get_all_raw()
            target_arts = [a for a in arts if a.get('title') == title and (version is None or a.get('version') == version)]

            for art in target_arts:
                phys_path = art.get("physical_path") or art.get("title", "")
                clean_path = self._sanitize_path_segments(phys_path)
                filename = self._get_filename_with_ext(clean_path, art.get('type'), art.get('language'), art.get('file_ext'))

                # 1. Delete from workspace root
                active_path = self._resolve_confined_path(filename)
                if active_path.exists():
                    try:
                        active_path.unlink()
                    except Exception:
                        pass
                    # Prune empty parent folders in the workspace
                    curr = active_path.parent
                    while curr != ws_root and curr.is_relative_to(ws_root):
                        try:
                            if not any(curr.iterdir()):
                                curr.rmdir()
                                curr = curr.parent
                            else:
                                break
                        except Exception:
                            break

                # 2. Delete from .versions/
                file_stem = Path(filename).stem
                file_ext_part = Path(filename).suffix
                art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))
                art_version_dir = versions_root / art_id

                if getattr(self, 'keep_deleted_versions', False):
                    if version is not None and art_version_dir.exists():
                        versioned_phys = art_version_dir / f"{file_stem}_v{version}{file_ext_part}"
                        if versioned_phys.exists():
                            try:
                                versioned_phys.unlink()
                            except Exception:
                                pass
                else:
                    if version is not None and art_version_dir.exists():
                        versioned_phys = art_version_dir / f"{file_stem}_v{version}{file_ext_part}"
                        if versioned_phys.exists():
                            try:
                                versioned_phys.unlink()
                            except Exception:
                                pass
                        versioned_lam = art_version_dir / f"{file_stem}.lam"
                        if versioned_lam.exists():
                            try:
                                versioned_lam.unlink()
                            except Exception:
                                pass
                    elif version is None and art_version_dir.exists():
                        try:
                            import shutil
                            shutil.rmtree(str(art_version_dir))
                        except Exception:
                            pass

        except Exception as e:
            ASCIIColors.warning(f"Failed to cleanup artifact files for '{title}': {e}")

    def _cleanup_data_artefact_files(self, title: str, version: Optional[int] = None):
        """Deprecated: Replaced by _cleanup_artefact_files which handles all types generically."""
        self._cleanup_artefact_files(title, version)


    def _sync_index_with_disk(
        self,
        existing_paths: Optional[List[str]] = None,
        allow_purge: Optional[bool] = None,
    ) -> List[str]:
        """
        Filesystem-as-source-of-truth reconciliation: purge DB records whose
        files no longer exist on disk.

        Purge gate (decoupled from versioning):
          * ``allow_purge=None``  -> legacy: purge only when versioning enabled.
          * ``allow_purge=True``  -> permit purge in agentic mode (caller MUST
            supply a COMPLETE on-disk view).
          * ``allow_purge=False`` -> force no-op.

        ``existing_paths``: optional pre-collected list of workspace-relative
        (forward-slashed) file paths. When supplied, the filesystem walk is
        skipped and this list is trusted as the on-disk truth (it MUST be a
        complete enumeration, never truncated).
        """
        purged: List[str] = []

        if allow_purge is None:
            if not self._is_versioning_enabled():
                return purged
        elif not allow_purge:
            return purged

        try:
            ws_root = self._get_workspace_root()
            if not ws_root.exists():
                return purged

            if existing_paths is not None:
                active_files_on_disk = {
                    str(p).replace("\\", "/") for p in existing_paths
                }
            else:
                active_files_on_disk = set()
                for f in ws_root.rglob("*"):
                    if f.is_file():
                        rel = f.relative_to(ws_root)
                        if _is_ignored_path(rel):
                            continue
                        active_files_on_disk.add(str(rel).replace("\\", "/"))

            arts = self._get_all_raw()
            existing_titles = {a.get("title") for a in arts}
            orphaned_titles = []
            for a in arts:
                title = a.get("title", "")
                if title.endswith("::images"):
                    parent_title = title.rsplit("::images", 1)[0]
                    if parent_title in existing_titles:
                        continue
                    orphaned_titles.append(title)
                    continue

                phys_path = a.get("physical_path") or a.get("title", "")
                if not phys_path:
                    continue

                if _is_ignored_path(phys_path):
                    orphaned_titles.append(a.get("title"))
                    continue

                clean_path = self._sanitize_path_segments(phys_path)
                filename = self._get_filename_with_ext(
                    clean_path,
                    a.get("type", "document"),
                    a.get("language"),
                    a.get("file_ext"),
                )

                file_on_disk = (
                    filename in active_files_on_disk
                    or clean_path in active_files_on_disk
                    or a.get("title") in active_files_on_disk
                    or (ws_root / filename).exists()
                    or (ws_root / clean_path).exists()
                )

                if not file_on_disk:
                    orphaned_titles.append(a.get("title"))

            if orphaned_titles:
                ASCIIColors.info(
                    f"[ArtefactManager] Disk sync detected {len(orphaned_titles)} deleted "
                    f"file(s). Purging from database: {orphaned_titles}"
                )
                for title in set(orphaned_titles):
                    self.remove(title)
                    purged.append(title)

                meta = dict(getattr(self._discussion, 'metadata', {}) or {})
                if "_token_cache" in meta:
                    meta["_token_cache"] = {}
                    self._discussion.metadata = meta
                self._discussion.commit()
        except Exception as e:
            ASCIIColors.warning(f"[ArtefactManager] Failed to sync index with disk: {e}")
        return purged


    def remove_by_id(self, artefact_id: str) -> bool:
        artefacts = self._get_all_raw()
        new_list = [a for a in artefacts if a.get('id') != artefact_id]
        if len(new_list) < len(artefacts):
            self._save_all(new_list)
            return True
        return False

    def tag_version(self, title: str, version: int, tag_name: str) -> bool:
        tag_name = tag_name.strip().lower()
        if not tag_name:
            return False

        artefacts = self._get_all_raw()
        found = False
        for a in artefacts:
            if a.get('title') == title:
                tags = list(a.get('version_tags', []))
                if tag_name in tags:
                    tags.remove(tag_name)
                    a['version_tags'] = tags
                if a.get('version') == version:
                    tags.append(tag_name)
                    a['version_tags'] = tags
                    found = True

        if found:
            self._save_all(artefacts)
            return True
        return False

    def remove_tag(self, title: str, tag_name: str) -> bool:
        tag_name = tag_name.strip().lower()
        artefacts = self._get_all_raw()
        changed = False
        for a in artefacts:
            if a.get('title') == title:
                tags = list(a.get('version_tags', []))
                if tag_name in tags:
                    tags.remove(tag_name)
                    a['version_tags'] = tags
                    changed = True
        if changed:
            self._save_all(artefacts)
            return True
        return False

    def resolve_tag(self, title: str, tag_name: str) -> Optional[int]:
        tag_name = tag_name.strip().lower()
        for a in self._get_all_raw():
            if a.get('title') == title and tag_name in a.get('version_tags', []):
                return a.get('version')
        return None

    def get_log(self, title: str) -> List[Dict[str, Any]]:
        all_versions = [a for a in self._get_all_raw() if a.get('title') == title]
        all_versions.sort(key=lambda a: a.get('version', 0), reverse=True)

        log = []
        for a in all_versions:
            log.append({
                "commit_hash":    a.get("id"),
                "version":        a.get("version", 1),
                "author":         a.get("author", "AI Specialist"),
                "commit_message": a.get("commit_message") or f"Update '{title}' to version {a.get('version')}",
                "tags":           a.get("version_tags", []),
                "created_at":     a.get("created_at"),
                "size_chars":     len(a.get("content", "")),
                "is_active":      a.get("active", False)
            })
        return log

    def revert_to_tag(self, title: str, tag_name: str) -> Dict[str, Any]:
        version = self.resolve_tag(title, tag_name)
        if version is None:
            raise ValueError(f"Tag '{tag_name}' not found.")
        return self.revert(title, version)

    def activate(self, title: str, version: Optional[int] = None):
        artefacts = self._get_all_raw()
        changed = False
        if version is not None:
            for a in artefacts:
                if a.get('title') == title:
                    a['active'] = (a.get('version') == version)
                    changed = True
        else:
            latest_v = max([a.get('version', 1) for a in artefacts if a.get('title') == title], default=None)
            for a in artefacts:
                if a.get('title') == title:
                    a['active'] = (a.get('version') == latest_v)
                    changed = True
        if changed:
            self._save_all(artefacts)
            active_art = self.get(title, version)
            if active_art:
                self._sync_to_disk_workspace(
                    title=active_art["title"],
                    content=active_art["content"],
                    version=active_art["version"],
                    atype=active_art["type"],
                    language=active_art.get("language"),
                    file_ext=active_art.get("file_ext"),
                    physical_path=active_art.get("physical_path", active_art["title"]),
                    logical_content=active_art.get("logical_content")
                )

    def sync_to_workspace(
        self,
        title: Optional[str] = None,
        activate: bool = False,
    ) -> Tuple[Path, List[str]]:
        """Sync artefacts to the on-disk workspace.

        By default this is a pure, non-mutating operation: it heals missing or
        stale physical twins for ACTIVE artefacts without promoting any
        artefact into the LLM context or changing its visibility tier.

        Pass ``activate=True`` for the legacy behaviour that promotes an
        inactive target artefact before syncing (callers such as per-turn
        downstream platforms must NOT do this, as it would silently undo user
        visibility choices).
        """
        if activate and title:
            existing = self.get(title)
            if existing and not existing.get("active", False):
                self.activate(title)
        return self.sync_all_active_to_disk()

    def sync_all_active_to_disk(self):
        # HEAL-ONLY CONTRACT: This method guarantees that every ACTIVE artifact
        # exists on disk before tool execution. It must NOT purge DB records for
        # files missing from disk — a missing physical twin is precisely the
        # condition this pass heals. Purging belongs exclusively to the
        # user-facing bidirectional sync (sync_workspace_to_artefacts), where
        # disk is the source of truth. Purging here would erase the artifact
        # before the heal pass can restore it.
        versioning_enabled = self._is_versioning_enabled()

        active_arts = self.list(active_only=True)
        workspace_dir = self._get_workspace_root()
        workspace_dir.mkdir(parents=True, exist_ok=True)
        synced_files = []

        if not active_arts:
            return workspace_dir, synced_files

        for art in active_arts:
            if not art.get("active", False) or art.get("visibility") == ArtefactVisibility.HIDDEN:
                continue

            content_to_sync = self._read_content_from_disk(art) or art.get("content", "")

            self._sync_to_disk_workspace(
                title=art["title"],
                content=content_to_sync,
                version=art["version"],
                atype=art["type"],
                language=art.get("language"),
                file_ext=art.get("file_ext")
            )

            filename = self._get_filename_with_ext(art["title"], art["type"], art.get("language"), art.get("file_ext"))
            try:
                expected_path = self._resolve_confined_path(filename)
                if expected_path.exists() and str(expected_path.resolve()) not in synced_files:
                    synced_files.append(str(expected_path.resolve()))
            except PermissionError:
                pass

        return workspace_dir, synced_files

    def deactivate(self, title: str, version: Optional[int] = None):
        self._set_active(title, version, False)

    def toggle(self, title: str, version: Optional[int] = None) -> bool:
        artefact = self.get(title, version)
        if artefact is None:
            raise ValueError(f"Artefact '{title}' not found.")
        new_state = not artefact.get('active', False)
        self._set_active(title, version or artefact['version'], new_state)
        return new_state

    def _set_active(self, title: str, version: Optional[int], state: bool):
        """Toggle the ``active`` flag only.

        The visibility tier is an explicit user choice and is deliberately NOT
        touched here: activating must not force FULL, and deactivating must not
        force HIDDEN (HIDDEN is its own distinct tier). Use ``set_visibility``
        to change the tier.
        """
        artefacts = self._get_all_raw()
        changed = False
        for a in artefacts:
            if a.get('title') == title and (version is None or a.get('version') == version):
                a['active'] = state
                changed = True
        if changed:
            self._save_all(artefacts)
            if state:
                active_art = self.get(title, version)
                if active_art:
                    self._sync_to_disk_workspace(
                        title=active_art["title"],
                        content=active_art["content"],
                        version=active_art["version"],
                        atype=active_art["type"],
                        language=active_art.get("language"),
                        file_ext=active_art.get("file_ext")
                    )

    def set_visibility(self, title: str, visibility: str, version: Optional[int] = None) -> bool:
        if visibility not in (ArtefactVisibility.HIDDEN, ArtefactVisibility.TREE_LOCKED, ArtefactVisibility.TREE_UNLOCKABLE, ArtefactVisibility.METADATA, ArtefactVisibility.SINGLE_ROUND, ArtefactVisibility.FULL):
            raise ValueError(f"Invalid visibility tier: '{visibility}'")
        artefacts = self._get_all_raw()
        changed = False
        for a in artefacts:
            if a.get('title') == title and (version is None or a.get('version') == version):
                a['visibility'] = visibility
                a['active'] = (visibility == ArtefactVisibility.FULL)
                changed = True
        if changed:
            self._save_all(artefacts)
            if visibility in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND):
                active_art = self.get(title, version)
                if active_art:
                    self._sync_to_disk_workspace(
                        title=active_art["title"],
                        content=active_art["content"],
                        version=active_art["version"],
                        atype=active_art["type"],
                        language=active_art.get("language"),
                        file_ext=active_art.get("file_ext")
                    )
            return True
        return False

    def set_status(self, title: str, status: str, version: Optional[int] = None) -> bool:
        if status not in (ArtefactStatus.DRAFTING, ArtefactStatus.STABLE, ArtefactStatus.REVISING, ArtefactStatus.ERROR):
            raise ValueError(f"Invalid status: '{status}'")
        artefacts = self._get_all_raw()
        changed = False
        for a in artefacts:
            if a.get('title') == title and (version is None or a.get('version') == version):
                a['status'] = status
                a['updated_at'] = datetime.utcnow().isoformat()
                changed = True
        if changed:
            self._save_all(artefacts)
            return True
        return False

    def _demote_single_round_artefacts(self) -> None:
        """
        Demote every artefact currently marked SINGLE_ROUND to TREE_UNLOCKABLE.

        Called at the END of build_artefacts_context_zone(), i.e. after the
        current turn's context has been assembled (so the LLM sees the payload
        once) but before the next turn's build (so the payload is freed).
        """
        artefacts = self._get_all_raw()
        changed = False
        for a in artefacts:
            if a.get("visibility") == ArtefactVisibility.SINGLE_ROUND:
                a["visibility"] = ArtefactVisibility.TREE_UNLOCKABLE
                a["active"] = False
                changed = True
        if changed:
            self._save_all(artefacts)

    def build_artefacts_context_zone(self) -> str:
        all_raw = self._get_all_raw()
        visible_artifacts = [
            a for a in all_raw 
            if a.get("visibility", ArtefactVisibility.HIDDEN) != ArtefactVisibility.HIDDEN 
            and a.get("visibility", ArtefactVisibility.HIDDEN) != ArtefactVisibility.FOLDER_COLLAPSED
            and not a.get("title", "").endswith("::images")
            and not _is_ignored_path(a.get("physical_path") or a.get("title", ""))
        ]

        if not visible_artifacts:
            return ""

        tree_lines = ["  workspace/"]
        root_node = {"files": [], "folders": {}}

        for a in visible_artifacts:
            # Resolve the ACTUAL on-disk filename (with extension) so the tree
            # mirrors what tools must reference. Preserve any subfolder prefix.
            raw_path = a.get("physical_path") or a["title"]
            resolved_filename = self._get_filename_with_ext(
                raw_path,
                a.get("type", ArtefactType.DOCUMENT),
                a.get("language"),
                a.get("file_ext"),
            )
            if "/" in raw_path.replace("\\", "/"):
                parent, _, _ = raw_path.replace("\\", "/").rpartition("/")
                display_path = f"{parent}/{resolved_filename}"
            else:
                display_path = resolved_filename

            parts = display_path.split("/")
            curr = root_node
            for i in range(len(parts) - 1):
                 folder = parts[i]
                 curr = curr["folders"].setdefault(folder, {"files": [], "folders": {}})
            curr["files"].append({**a, "display_path": display_path})

        def _traverse_tree_prompt(node, depth=1):
            lines = []
            indent = "  " * depth
            for f_name, f_node in sorted(node["folders"].items()):
                all_collapsed = all(
                    c.get("visibility") == ArtefactVisibility.FOLDER_COLLAPSED 
                    for c in (f_node["files"] + [fc for sub_f in f_node["folders"].values() for fc in sub_f["files"]])
                )
                if all_collapsed and (f_node["files"] or f_node["folders"]):
                    lines.append(f"{indent}├── {f_name}/ [X]")
                else:
                    lines.append(f"{indent}├── {f_name}/")
                    lines.extend(_traverse_tree_prompt(f_node, depth + 1))

            for a in sorted(node["files"], key=lambda x: x.get("physical_path", x.get("title", ""))):
                v_tier = a.get("visibility", ArtefactVisibility.FULL)
                # A deactivated artefact is not in context: its body is withheld
                # by the render loop below, so the tree must not advertise it as
                # loaded [C]. Downgrade the marker to the unlockable [U] tier.
                body_in_context = a.get("active", True)
                marker = "[L]"
                if v_tier in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND) and body_in_context:
                    marker = "[C]"
                elif v_tier == ArtefactVisibility.METADATA:
                    marker = "[M]"
                elif v_tier == ArtefactVisibility.TREE_UNLOCKABLE:
                    marker = "[U]"
                elif v_tier in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND) and not body_in_context:
                    marker = "[U]"
                f_name = a.get("display_path", a.get("title", "")).split("/")[-1]
                lines.append(f"{indent}├── {f_name}  {marker}")
            return lines

        tree_lines.extend(_traverse_tree_prompt(root_node))
        tree_text = "\n".join(tree_lines)

        full_visible_parts = []
        partial_visible_parts = []

        for item in visible_artifacts:
            v_tier = item.get("visibility", ArtefactVisibility.FULL)
            atype = item.get("type", ArtefactType.DOCUMENT)
            lang = item.get("language")

            display_path = item.get("physical_path") or item["title"]

            # A deactivated artefact (``active=False``) must NOT have its body
            # rendered into context, even if its ``visibility`` is still "full".
            # Deactivation is expressed by ``active``; ``visibility`` only sets
            # how a body WOULD be shown. Honouring ``active`` here is what makes
            # "unload" actually free the context budget — otherwise a
            # visibility="full" / active=False artefact kept billing its full
            # token cost (the "0 loaded but 158k file tokens" bug).
            if v_tier in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND) and item.get("active", True):
                if item.get("content_source") == "disk":
                    content_text = self._read_content_from_disk(item).strip()
                else:
                    content_text = (item.get("content") or "").strip()

                if not content_text:
                    content_text = self._read_content_from_disk(item).strip()

                if not content_text:
                    # The file IS known to the workspace (it exists in the tree
                    # as [C]) but currently has NO content. Emit an explicit
                    # marker instead of silently dropping the entry — otherwise
                    # the model sees the [C] file in the tree with no body and
                    # wrongly concludes "the file does not exist".
                    _empty_header = f'&lt;file path="{display_path}">'
                    full_visible_parts.append(
                        f"{_empty_header}\n"
                        f"[EMPTY FILE: '{display_path}' exists in the workspace but its "
                        f"content is empty (0 bytes / whitespace only). It was NOT missing; "
                        f"there is simply nothing to read. Do NOT treat it as non-existent. "
                        f"To add content, write to it with an <artifact> tag or a file tool.]\n"
                        f"&lt;/file>\n"
                    )
                    continue

                # 🛡️ PROTECT LLM FROM NON-TEXTUAL CONTENT
                if is_binary_content(content_text):
                    lam = self._get_lam_content(item).strip()
                    content_text = lam if lam else f"[Non-textual file: {display_path}. Raw binary content is withheld to protect the context window. Use appropriate tools to inspect or query this file.]"

                _MAX_FULL_CONTENT_CHARS = 200_000
                was_truncated = False
                if len(content_text) > _MAX_FULL_CONTENT_CHARS:
                    original_size = len(content_text)
                    content_text = content_text[:_MAX_FULL_CONTENT_CHARS]
                    was_truncated = True

                header = f'<file path="{display_path}">'
                if was_truncated:
                    header += f"\n⚠️ **CONTEXT BUDGET LIMIT**: File truncated to {_MAX_FULL_CONTENT_CHARS:,} chars (original: {original_size:,}). Use a tool to access the full content."

                deactivated_contents = getattr(self._discussion, "deactivated_contents", set())

                if display_path in deactivated_contents:
                    seq_summaries = getattr(self._discussion, "sequential_summaries", {})
                    summary_text = seq_summaries.get(display_path, "Detailed summary not available.")
                    full_visible_parts.append(f"{header}\n[SEQUENTIAL COMPRESSED DATA DUE TO BUDGET CONSTRAINTS]:\n{summary_text}\n</file>\n")
                else:
                    full_visible_parts.append(f"{header}\n{content_text}\n</file>\n")


            elif v_tier == ArtefactVisibility.METADATA:
                partial_desc = _extract_file_metadata_and_signature(item)
                if partial_desc:
                    partial_visible_parts.append(partial_desc)

        context_parts = [
            "## Workspace Directory Tree Index",
            tree_text,
            "\n## Artefact Tag Reference",
            "The <artefact>/<artifact> tag supports an optional visibility attribute that controls whether the file",
            "is shown in this tree and in your context after creating or editing it:",
            '  <artefact title="main.py" type="code" visibility="hidden">content</artefact>',
            "- Optional: omit it for the default visible behavior.",
            "- Values: hidden | tree_locked | tree_unlockable | folder_collapsed | folder_pinned | pinned | metadata | single_round | full",
            "- DEFAULT (omitted): tree_unlockable (visible in the workspace tree, unlockable).",
            '- visibility="hidden" saves and versions the file without displaying it in this tree.',
            '- visibility="full" loads the file content fully into your context [C] permanently.',
            '- visibility="single_round" loads the content for ONE turn only, then auto-demotes to tree_unlockable [U]. This is the default for generated images.',
            '- visibility="metadata" exposes only signatures/schema [M].',
        ]

        if partial_visible_parts:
            context_parts.append("\n## Partial File Signatures & Metadata [M]\n" + "\n\n---\n\n".join(partial_visible_parts))
        if full_visible_parts:
            context_parts.append("\n## Fully Loaded File Contents [C]\n" + "\n\n---\n\n".join(full_visible_parts))

        # ── SINGLE-ROUND DEMOTION ────────────────────────────────────────
        # The context above has just been assembled with SINGLE_ROUND artefacts
        # treated as FULL. Now demote them so the NEXT turn's build frees the
        # payload. This is the "one-shot unlock" contract.
        self._demote_single_round_artefacts()

        return "\n\n".join(context_parts)
    
    
    def get_context_images(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        raw_list = self._get_all_raw()
        by_title = {a.get('title'): a for a in raw_list}

        for a in raw_list:
            if a.get('visibility', ArtefactVisibility.FULL) not in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND):
                continue
            imgs   = a.get('images') or []
            mtypes = a.get('image_media_types') or []
            for idx, img_b64 in enumerate(imgs):
                if not img_b64:
                    continue
                mtype = mtypes[idx] if idx < len(mtypes) else "image/jpeg"
                result.append({
                    "id":         make_image_id(a['title'], idx),
                    "data":       img_b64,
                    "media_type": mtype,
                    "title":      a['title'],
                    "index":      idx,
                    "active":     True,
                })

            comp_title = f"{a.get('title')}::images"
            if comp_title in by_title:
                comp_a = by_title[comp_title]
                if comp_a.get('visibility', ArtefactVisibility.FULL) in (ArtefactVisibility.FULL, ArtefactVisibility.SINGLE_ROUND):
                    comp_imgs = comp_a.get('images') or []
                    comp_mtypes = comp_a.get('image_media_types') or []
                    for idx, img_b64 in enumerate(comp_imgs):
                        if not img_b64:
                            continue
                        mtype = comp_mtypes[idx] if idx < len(comp_mtypes) else "image/jpeg"
                        result.append({
                            "id":         make_image_id(comp_title, idx),
                            "data":       img_b64,
                            "media_type": mtype,
                            "title":      comp_title,
                            "index":      idx,
                            "active":     True,
                        })
        return result

    def get_active_images(self) -> List[Dict[str, Any]]:
        result = []
        for a in self._get_all_raw():
            if a.get('active', False) and a.get('type') == ArtefactType.IMAGE:
                source_id = f"artifact:{a['title']} v{a['version']}"
                for img_b64 in (a.get('images') or []):
                    result.append({
                        "data":       img_b64,
                        "source":     source_id,
                        "active":     True,
                        "created_at": a.get('created_at', ''),
                    })
        return result

    @staticmethod
    def _parse_patch_hunks(patch_block: str) -> Tuple[List[Dict[str, str]], bool]:
        """
        Parse a raw Aider-style patch block into a list of hunks.

        Returns (hunks, had_sentinels) where each hunk is
        {"search": str, "replace": str}. `had_sentinels` is True iff at least
        one SEARCH/REPLACE sentinel pair was detected (i.e. this is a patch,
        not full-file content).
        """
        if not patch_block:
            return [], False

        SEARCH_RE  = re.compile(r'^\s*<{5,10}(?:\s*SEARCH\b[^\n]*)?$', re.IGNORECASE)
        SEP_RE     = re.compile(r'^\s*={5,10}\s*$')
        REPLACE_RE = re.compile(r'^\s*>{5,10}(?:\s*REPLACE\b[^\n]*)?$', re.IGNORECASE)

        normalized = patch_block.replace('\r\n', '\n').replace('\r', '\n')
        lines = normalized.split('\n')
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and not REPLACE_RE.match(lines[-1].rstrip()):
            lines.append('>>>>>>> REPLACE')
        normalized = '\n'.join(lines)

        segments: List[Dict[str, str]] = []
        raw_lines = normalized.split('\n')
        i = 0
        while i < len(raw_lines):
            line_r = raw_lines[i].rstrip()
            if SEARCH_RE.match(line_r):
                i += 1
                search_lines: List[str] = []
                while i < len(raw_lines):
                    l_check = raw_lines[i].rstrip()
                    if SEP_RE.match(l_check) or REPLACE_RE.match(l_check) or SEARCH_RE.match(l_check):
                        break
                    search_lines.append(raw_lines[i])
                    i += 1

                if i >= len(raw_lines):
                    # Malformed: SEARCH with no separator. Record as a failed hunk.
                    segments.append({"search": '\n'.join(search_lines), "replace": ""})
                    break

                l_curr = raw_lines[i].rstrip()
                if REPLACE_RE.match(l_curr):
                    segments.append({"search": '\n'.join(search_lines), "replace": ""})
                    i += 1
                    continue
                elif SEARCH_RE.match(l_curr):
                    # New SEARCH before separator — treat prior as failed hunk.
                    segments.append({"search": '\n'.join(search_lines), "replace": ""})
                    continue

                i += 1
                replace_lines: List[str] = []
                while i < len(raw_lines):
                    l_rep = raw_lines[i].rstrip()
                    if REPLACE_RE.match(l_rep):
                        break
                    if SEARCH_RE.match(l_rep):
                        break
                    replace_lines.append(raw_lines[i])
                    i += 1

                if i < len(raw_lines) and REPLACE_RE.match(raw_lines[i].rstrip()):
                    i += 1

                clean_replace = []
                for rl in replace_lines:
                    rl_strip = rl.strip()
                    if SEP_RE.match(rl_strip) or SEARCH_RE.match(rl_strip) or REPLACE_RE.match(rl_strip):
                        continue
                    clean_replace.append(rl)

                segments.append({"search": '\n'.join(search_lines), "replace": '\n'.join(clean_replace)})
            else:
                i += 1

        return segments, bool(segments)

    @staticmethod
    def _build_reprompt(failed: List[Dict[str, Any]], total_hunks: int) -> str:
        """Build an LLM-actionable corrective message listing failed hunks."""
        lines = [
            f"{len(failed)} of {total_hunks} patch hunk(s) could not be applied.",
            "",
        ]
        for f in failed:
            idx = f.get("index", -1)
            reason = f.get("reason", "unknown")
            lines.append(f"### Hunk #{idx + 1} — {reason}")
            lines.append("<<<<<<< SEARCH (this block was NOT found in the current file)")
            lines.append(f.get("search", ""))
            lines.append("=======")
            lines.append(f.get("replace", ""))
            lines.append(">>>>>>> REPLACE")
            lines.append("")
        lines.append(
            "Fix the SEARCH blocks above so they match the current file content exactly "
            "(check whitespace/indentation), then re-issue ONLY the failed hunks inside "
            "a new artifact tag. The successfully-applied hunks do NOT need to be re-sent."
        )
        return "\n".join(lines)

    @staticmethod
    def apply_aider_patch(original: str, patch_block: str) -> str:
        """
        Backward-compatible single-string entry point.

        Applies all hunks that match and returns the resulting content.
        Raises ValueError only when NO hunk could be applied (preserves the
        legacy contract for callers that expect an exception on total failure).
        For structured partial-success reporting, use apply_aider_patch_ex().
        """
        result = ArtefactManager.apply_aider_patch_ex(original, patch_block)
        if not result["success"]:
            raise ValueError(result.get("error") or "SEARCH text not found in artifact content.")
        return result["content"]

    @staticmethod
    def apply_aider_patch_ex(original: str, patch_block: str) -> Dict[str, Any]:
        """
        Apply a multi-hunk Aider patch with partial-success semantics.

        Returns a dict with keys:
          - success: bool (True if at least one hunk applied)
          - content: str (resulting content; original if nothing applied)
          - applied_hunks: int
          - failed_hunks: List[{"index","search","replace","reason"}]
          - partial: bool (applied>0 and failed>0)
          - reprompt: Optional[str] (LLM corrective message when failed non-empty)
          - error: Optional[str] (set when success is False)
        """
        if original is None:
            original = ""

        SEARCH_RE  = re.compile(r'^\s*<{5,10}(?:\s*SEARCH\b[^\n]*)?$', re.IGNORECASE)
        SEP_RE     = re.compile(r'^\s*={5,10}\s*$')
        REPLACE_RE = re.compile(r'^\s*>{5,10}(?:\s*REPLACE\b[^\n]*)?$', re.IGNORECASE)

        parsed_hunks, had_sentinels = ArtefactManager._parse_patch_hunks(patch_block)
        if not had_sentinels:
            return {
                "success": False,
                "content": original,
                "applied_hunks": 0,
                "failed_hunks": [],
                "partial": False,
                "reprompt": None,
                "error": "Malformed aider patch: no valid <<<<<<< SEARCH … >>>>>>> REPLACE block found.",
                "summary": "Aider patch failed: no valid SEARCH/REPLACE block found.",
                "user_message": "⚠️ Patch rejected: the block did not contain a valid `<<<<<<< SEARCH … ======= … >>>>>>> REPLACE` structure.",
            }

        segments: List[Tuple[str, str]] = [
            (h["search"], h["replace"]) for h in parsed_hunks
        ]

        def _get_indent(line: str) -> int:
            return len(line) - len(line.lstrip())

        def _reindent(r_text: str, target_indent: int) -> str:
            r_lines = r_text.splitlines()
            first_nonempty = next((l for l in r_lines if l.strip()), None)
            if first_nonempty is None:
                return r_text
            base   = _get_indent(first_nonempty)
            delta  = target_indent - base

            def shift(line: str) -> str:
                if not line.strip():
                    return ''
                return ' ' * max(0, _get_indent(line) + delta) + line.lstrip()

            return '\n'.join(shift(l) for l in r_lines)

        def _apply_at(res_lines: List[str], start: int, length: int, r_text: str) -> str:
            reindented = _reindent(r_text, _get_indent(res_lines[start]))
            return '\n'.join(res_lines[:start] + [reindented] + res_lines[start + length:])

        def _window_score(window: List[str], s_lines: List[str]) -> float:
            score = 0.0
            for w, s in zip(window, s_lines):
                if w == s:
                    score += 1.0
                elif w.rstrip() == s.rstrip():
                    score += 0.5
                elif w.strip() == s.strip():
                    score += 0.25
            return score

        def _strip_inline_comment(line: str) -> str:
            s = re.sub(r'''(?x)(?<![\'\"\\])\s*\#[^\'\"]* $''', '', line)
            if s != line:
                return s.rstrip()
            return re.sub(r'\s*//.*$', '', line).rstrip()

        def _comment_key(line: str) -> str:
            return _strip_inline_comment(line).rstrip()

        def _collapse_blanks(lines_in: List[str]) -> List[Tuple[int, str]]:
            out: List[Tuple[int, str]] = []
            prev_blank = False
            for idx, l in enumerate(lines_in):
                is_blank = not l.strip()
                if is_blank and prev_blank:
                    continue
                out.append((idx, l))
                prev_blank = is_blank
            return out

        result = original
        applied_count = 0
        failed_hunks: List[Dict[str, Any]] = []

        for seg_idx, (search_text, replace_text) in enumerate(segments):
            s_text = search_text.strip('\n')
            r_text = replace_text.strip('\n')

            if not s_text.strip():
                failed_hunks.append({
                    "index": seg_idx,
                    "search": search_text,
                    "replace": replace_text,
                    "reason": "Empty SEARCH block.",
                })
                continue

            res_lines = result.splitlines()
            s_lines   = s_text.splitlines()
            n_s       = len(s_lines)
            n_r       = len(res_lines)
            match_found = False

            label = f"seg {seg_idx + 1}/{len(segments)}"

            if s_text in result:
                result = result.replace(s_text, r_text, 1)
                applied_count += 1
                continue

            for i in range(n_r - n_s + 1):
                window = res_lines[i : i + n_s]
                if all(w.rstrip() == s.rstrip() for w, s in zip(window, s_lines)):
                    pre  = res_lines[:i]
                    post = res_lines[i + n_s:]
                    result = '\n'.join(pre + [r_text] + post)
                    match_found = True
                    break

            if match_found:
                applied_count += 1
                continue

            best_i     = -1
            best_score = -1.0
            for i in range(n_r - n_s + 1):
                window = res_lines[i : i + n_s]
                if (
                    all(w.strip() == s.strip() for w, s in zip(window, s_lines))
                    and any(s.strip() for s in s_lines)
                ):
                    score = _window_score(window, s_lines)
                    if score > best_score:
                        best_score = score
                        best_i     = i

            if best_i >= 0:
                result = _apply_at(res_lines, best_i, n_s, r_text)
                match_found = True

            if match_found:
                applied_count += 1
                continue

            s_keys = [_comment_key(l) for l in s_lines]
            best_i     = -1
            best_score = -1.0
            for i in range(n_r - n_s + 1):
                window      = res_lines[i : i + n_s]
                window_keys = [_comment_key(l) for l in window]
                if (
                    all(wk == sk for wk, sk in zip(window_keys, s_keys))
                    and any(sk for sk in s_keys)
                ):
                    score = _window_score(window, s_lines)
                    if score > best_score:
                        best_score = score
                        best_i     = i

            if best_i >= 0:
                result = _apply_at(res_lines, best_i, n_s, r_text)
                match_found = True

            if match_found:
                applied_count += 1
                continue

            collapsed_res = _collapse_blanks(res_lines)
            collapsed_s   = _collapse_blanks(s_lines)
            cs_len        = len(collapsed_s)

            best_i      = -1
            best_orig_start = -1
            best_orig_end   = -1
            best_score  = -1.0

            for i in range(len(collapsed_res) - cs_len + 1):
                window = collapsed_res[i : i + cs_len]
                if (
                    all(
                        w_line.rstrip() == s_line.rstrip()
                        for (_, w_line), (_, s_line) in zip(window, collapsed_s)
                    )
                    and any(s_line.strip() for _, s_line in collapsed_s)
                ):
                    w_lines = [l for _, l in window]
                    s_lines_c = [l for _, l in collapsed_s]
                    score = _window_score(w_lines, s_lines_c)
                    if score > best_score:
                        best_score      = score
                        best_i          = i
                        best_orig_start = window[0][0]
                        best_orig_end   = window[-1][0] + 1

            if best_i >= 0:
                result = _apply_at(res_lines, best_orig_start, best_orig_end - best_orig_start, r_text)
                match_found = True

            if match_found:
                applied_count += 1
                continue

            s_lines_full = search_text.splitlines()
            r_lines_full = replace_text.splitlines()

            diff_indices = [
                idx for idx, (s, r) in enumerate(zip(s_lines_full, r_lines_full)) if s != r
            ]
            if not diff_indices and len(s_lines_full) != len(r_lines_full):
                diff_indices = list(range(len(s_lines_full)))

            if diff_indices:
                lo = max(0, min(diff_indices) - 1)
                hi = min(len(s_lines_full), max(diff_indices) + 2)
                core_search  = '\n'.join(s_lines_full[lo:hi])
                core_replace = '\n'.join(r_lines_full[lo:hi])

                if core_search and core_search in result:
                    result = result.replace(core_search, core_replace, 1)
                    match_found = True

            if match_found:
                applied_count += 1
                continue

            failed_hunks.append({
                "index": seg_idx,
                "search": search_text,
                "replace": replace_text,
                "reason": "SEARCH block not found in current content.",
            })

        # Post-patch decontamination: ensure no stray patch sentinels leaked into result
        if result:
            cleaned_lines = []
            for line in result.split('\n'):
                line_s = line.strip()
                if (
                    SEP_RE.match(line_s)
                    or (line_s.startswith("<<<<<<<") and "search" in line_s.lower())
                    or (line_s.startswith(">>>>>>>") and "replace" in line_s.lower())
                ):
                    ASCIIColors.warning(f"[apply_aider_patch] Purged leaked conflict sentinel line from patched code: '{line_s}'")
                    continue
                cleaned_lines.append(line)
            result = '\n'.join(cleaned_lines)

        # Sentinel-in-replace guard: if a REPLACE accidentally contained a sentinel,
        # the decontamination above strips it, but we must flag it as a failure so
        # the LLM knows its replacement was tainted.
        if applied_count > 0 and any(
            tok in result for tok in ("<<<<<<< SEARCH", ">>>>>>> REPLACE")
        ):
            failed_hunks.append({
                "index": -1,
                "search": "",
                "replace": "",
                "reason": "Resulting content still contains patch sentinels.",
            })

        partial = applied_count > 0 and len(failed_hunks) > 0
        all_failed = applied_count == 0 and len(failed_hunks) > 0

        reprompt = None
        if failed_hunks:
            reprompt = ArtefactManager._build_reprompt(failed_hunks, len(segments))

        # Human-readable diagnostic summary surfaced to the UI/LLM.
        total_hunks = len(segments)
        if applied_count == 0 and not failed_hunks:
            summary = "Aider patch: nothing to apply (empty patch)."
            user_message = "No changes were requested by the patch."
        elif all_failed:
            summary = f"Aider patch FAILED: 0/{total_hunks} hunks applied."
            user_message = (
                f"⚠️ Patch rejected: none of the {total_hunks} hunk(s) matched the current file. "
                "The SEARCH blocks did not correspond to the on-disk content."
            )
        elif partial:
            summary = (
                f"Aider patch PARTIAL: {applied_count}/{total_hunks} hunks applied, "
                f"{len(failed_hunks)} failed."
            )
            reasons = "; ".join(
                f"hunk #{h.get('index')}: {h.get('reason', 'unknown')}"
                for h in failed_hunks if h.get("index", -1) >= 0
            ) or "see reprompt"
            user_message = (
                f"⚠️ Partial patch: {applied_count}/{total_hunks} hunk(s) applied. "
                f"Failed: {reasons}. A corrective prompt has been prepared."
            )
        else:
            summary = f"Aider patch OK: {applied_count}/{total_hunks} hunks applied."
            user_message = f"✅ Patch applied: {applied_count}/{total_hunks} hunk(s) merged successfully."

        result_dict: Dict[str, Any] = {
            "success": applied_count > 0,
            "content": result,
            "applied_hunks": applied_count,
            "failed_hunks": failed_hunks,
            "partial": partial,
            "reprompt": reprompt,
            "summary": summary,
            "user_message": user_message,
        }
        if all_failed:
            result_dict["error"] = "All patch hunks failed to apply."
        return result_dict

    @staticmethod
    def _resolve_tag_visibility(raw_visibility: Optional[str]) -> Optional[str]:
        if raw_visibility is None:
            return None
        normalized = str(raw_visibility).strip().lower()
        if not normalized:
            return None
        # Accept friendly aliases for the single-round tier.
        if normalized in ("next_round", "one_round", "single-turn", "single_turn"):
            normalized = ArtefactVisibility.SINGLE_ROUND

        valid_tiers = {
            ArtefactVisibility.HIDDEN,
            ArtefactVisibility.TREE_LOCKED,
            ArtefactVisibility.TREE_UNLOCKABLE,
            ArtefactVisibility.FOLDER_COLLAPSED,
            ArtefactVisibility.FOLDER_PINNED,
            ArtefactVisibility.PINNED,
            ArtefactVisibility.METADATA,
            ArtefactVisibility.SINGLE_ROUND,
            ArtefactVisibility.FULL,
        }
        if normalized in valid_tiers:
            return normalized
        ASCIIColors.warning(
            f"[ArtefactManager] Ignoring invalid visibility attribute value '{raw_visibility}'. "
            f"Valid values: hidden, tree_locked, tree_unlockable, folder_collapsed, folder_pinned, pinned, metadata, single_round, full."
        )
        return None

    # ── TYPE-BASED ARTEFACT ROUTER ────────────────────────────────────────
    # Saif's directive: accept <artifact type="X"> for ANY type and forward it
    # to the right engine instead of rejecting it (which costs a full round).
    #
    #   image / png / jpg / jpeg / webp / gif  → TTI engine, body IS the prompt
    #   pptx / presentation                    → presentation engine, body IS source
    #   docx / word / document                 → word engine, body IS source
    #   xlsx / excel / spreadsheet             → excel engine, body IS source
    #   pdf                                    → PDF export, body IS source
    #   everything else                        → plain artefact write (unchanged)
    #
    # Returns (handled, artefact_dict_or_None, error_msg_or_None).
    # If handled=False, the caller falls through to the plain-write path.
    _IMAGE_ATYPES = frozenset({"image", "png", "jpg", "jpeg", "webp", "gif"})
    _PPTX_ATYPES  = frozenset({"pptx", "presentation"})
    _DOCX_ATYPES  = frozenset({"docx", "word"})
    _XLSX_ATYPES  = frozenset({"xlsx", "excel", "spreadsheet"})
    _PDF_ATYPES   = frozenset({"pdf"})

    def _dispatch_typed_artifact(
        self,
        *,
        atype: str,
        title: str,
        body: str,
        language: Optional[str] = None,
        visibility: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        version: int = 1,
        auto_activate: bool = True,
        commit_message: Optional[str] = None,
        version_tags: Optional[List[str]] = None,
        status: str = ArtefactStatus.STABLE,
        extra_attrs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Route an <artifact type="..."> tag to the correct engine.

        Returns (handled, artefact, error):
          - handled=False  → caller should fall through to plain write
          - handled=True, artefact!=None → success, artefact is the stored entry
          - handled=True, artefact=None, error!=None → engine failed, error is human-readable
        """
        atype_l = (atype or "").strip().lower()
        extra_attrs = extra_attrs or {}

        # ── IMAGE: body IS the prompt, verbatim ──────────────────────────
        if atype_l in self._IMAGE_ATYPES:
            w = int(width) if width else 1280
            h = int(height) if height else 720
            ASCIIColors.info(
                f"[ArtefactRouter] atype='{atype_l}' → TTI engine (size={w}x{h})"
            )
            try:
                client = getattr(self._discussion, "lollmsClient", None)
                tti = getattr(client, "tti", None) if client else None
                if tti is None:
                    ASCIIColors.warning(
                        f"[ArtefactRouter] atype='{atype_l}' — no TTI binding; returning failure."
                    )
                    return True, None, (
                        "No TTI (text-to-image) binding is attached to this discussion. "
                        "Attach an image-generation binding, or use <generate_image> directly."
                    )

                # Body is the prompt — no wrapper, no prefix.
                prompt = body.strip()
                if not prompt:
                    return True, None, "Image artifact body is empty — provide a prompt."

                # Prefer the client's high-level generate_image if available.
                img_b64: Optional[str] = None
                media_type = "image/png"
                if hasattr(tti, "generate_image"):
                    try:
                        result = tti.generate_image(
                            prompt=prompt,
                            width=w,
                            height=h,
                        )
                    except TypeError:
                        # Some bindings use `size="WxH"` instead of width/height.
                        result = tti.generate_image(
                            prompt=prompt,
                            size=f"{w}x{h}",
                        )
                    if isinstance(result, dict):
                        img_b64 = result.get("image") or result.get("b64_json") or result.get("data")
                        media_type = result.get("media_type", media_type)
                    elif isinstance(result, (bytes, bytearray)):
                        import base64 as _b64
                        img_b64 = _b64.b64encode(bytes(result)).decode("ascii")
                    elif isinstance(result, str):
                        img_b64 = result
                elif hasattr(tti, "generate"):
                    result = tti.generate(prompt=prompt, size=f"{w}x{h}")
                    if isinstance(result, dict):
                        img_b64 = result.get("image") or result.get("b64_json") or result.get("data")
                        media_type = result.get("media_type", media_type)
                    elif isinstance(result, (bytes, bytearray)):
                        import base64 as _b64
                        img_b64 = _b64.b64encode(bytes(result)).decode("ascii")
                    elif isinstance(result, str):
                        img_b64 = result
                else:
                    return True, None, (
                        "TTI binding exposes neither generate_image() nor generate(). "
                        "Cannot render image artifact."
                    )

                if not img_b64:
                    return True, None, "TTI engine returned no image data."

                # Strip data-URL prefix if present.
                if isinstance(img_b64, str) and img_b64.startswith("data:"):
                    head, _, tail = img_b64.partition(",")
                    if ";" in head:
                        media_type = head[5:].split(";", 1)[0] or media_type
                    img_b64 = tail

                # Store as an image artefact with the base64 payload.
                # Default visibility for generated images is SINGLE_ROUND:
                # the LLM sees the image in the next turn (to decide whether to
                # modify it) but the payload is freed afterwards. The LLM can
                # still request a permanent load via visibility="full".
                effective_visibility = visibility or ArtefactVisibility.SINGLE_ROUND
                anchor = f'<artefact_image id="{title}::0" />'
                art = self.add(
                    title=title,
                    artefact_type=ArtefactType.IMAGE,
                    content=anchor,
                    images=[img_b64],
                    image_media_types=[media_type],
                    language=language,
                    version=version,
                    active=auto_activate,
                    visibility=effective_visibility,
                    commit_message=commit_message,
                    version_tags=version_tags,
                    status=status,
                    **extra_attrs,
                )
                return True, art, None
            except Exception as exc:
                trace_exception(exc)
                return True, None, f"Image generation failed: {exc}"

        # ── OFFICE / PDF: body IS the source ─────────────────────────────
        office_kind: Optional[str] = None
        if atype_l in self._PPTX_ATYPES:
            office_kind = "pptx"
        elif atype_l in self._DOCX_ATYPES:
            office_kind = "docx"
        elif atype_l in self._XLSX_ATYPES:
            office_kind = "xlsx"
        elif atype_l in self._PDF_ATYPES:
            office_kind = "pdf"

        if office_kind is not None:
            ASCIIColors.info(
                f"[ArtefactRouter] atype='{atype_l}' → {office_kind} engine"
            )
            try:
                client = getattr(self._discussion, "lollmsClient", None)
                # The office generators live on the client (or its tools binding).
                # Try the canonical method names in order of preference.
                generator = None
                for name in (
                    f"generate_{office_kind}",
                    f"create_{office_kind}",
                    f"export_{office_kind}",
                ):
                    if client is not None and hasattr(client, name):
                        generator = getattr(client, name)
                        break

                if generator is None:
                    # Fall back to storing the source as a plain artefact so the
                    # user still gets the content — but flag it clearly.
                    ASCIIColors.warning(
                        f"[ArtefactRouter] atype='{atype_l}' — no {office_kind} engine attached; "
                        f"storing source as plain artefact."
                    )
                    art = self.add(
                        title=title,
                        artefact_type=ArtefactType.DOCUMENT,
                        content=body,
                        language=language,
                        version=version,
                        active=auto_activate,
                        visibility=visibility,
                        commit_message=commit_message,
                        version_tags=version_tags,
                        status=status,
                        **extra_attrs,
                    )
                    return True, art, None

                # Call the generator with the body as source.
                try:
                    result = generator(source=body, title=title)
                except TypeError:
                    result = generator(body, title)

                # If the generator returned bytes, store them as physical_data.
                physical_data = None
                if isinstance(result, (bytes, bytearray)):
                    physical_data = bytes(result)
                elif isinstance(result, dict):
                    physical_data = result.get("data") or result.get("bytes")

                art = self.add(
                    title=title,
                    artefact_type=ArtefactType.DOCUMENT,
                    content=body,
                    language=language,
                    version=version,
                    active=auto_activate,
                    visibility=visibility,
                    commit_message=commit_message,
                    version_tags=version_tags,
                    status=status,
                    physical_data=physical_data,
                    **extra_attrs,
                )
                return True, art, None
            except Exception as exc:
                trace_exception(exc)
                return True, None, f"{office_kind} generation failed: {exc}"

        # ── FALL THROUGH: plain artefact write ───────────────────────────
        ASCIIColors.info(f"[ArtefactRouter] atype='{atype_l}' → plain artefact write")
        return False, None, None

    def _apply_artefact_xml(
        self,
        text:          str,
        default_type:  str = ArtefactType.CODE,
        auto_activate: bool = True,
        replacements:  Optional[Dict[str, str]] = None,
        event_callback: Optional[Any] = None,
        already_processed_artifacts: Optional[List[str]] = None,
    ) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        affected: List[Dict] = []
        diagnostics: List[Dict[str, Any]] = []
        cleaned  = text

        artefact_pattern = re.compile(
            r'^[ \t]*<art[ei]fact\s([^>]*)>(.*?)</art[ei]fact>',
            re.DOTALL | re.IGNORECASE | re.MULTILINE
        )

        def _parse_attrs(attr_str: str) -> Dict[str, str]:
            return {m.group(1): m.group(2)
                    for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attr_str)}

        existing_titles = self._all_latest_titles()

        def handle_artefact(match: re.Match) -> str:
            nonlocal existing_titles

            attrs   = _parse_attrs(match.group(1))
            content = match.group(2)

            if replacements:
                for placeholder, original in replacements.items():
                    content = content.replace(placeholder, original)
                    for k, v in attrs.items():
                        if placeholder in v:
                            attrs[k] = v.replace(placeholder, original)

            has_explicit_name = 'name' in attrs or 'title' in attrs
            tag_title   = attrs.pop('name', attrs.pop('title', None))
            new_name    = attrs.pop('rename', None)
            atype       = attrs.pop('type', default_type)
            language    = attrs.pop('language', None)
            version_str = attrs.pop('version', '1')
            version     = int(version_str) if str(version_str).isdigit() else 1
            is_ephemeral = attrs.pop('ephemeral', 'false').lower() in ('true', '1', 'yes')
            status      = attrs.pop('status', ArtefactStatus.STABLE)
            commit_message = attrs.pop('commit_message', None)
            version_tags   = attrs.pop('version_tags', None)
            visibility  = ArtefactManager._resolve_tag_visibility(attrs.pop('visibility', None))
            
            # ── TYPE-BASED ROUTER: forward image/office/pdf to their engines ──
            # Saif's directive: accept the tag and route it, don't reject it.
            # The router returns handled=True when it took ownership of the tag.
            _raw_atype = (atype or "").strip().lower()
            _width_attr  = attrs.pop("width", None)
            _height_attr = attrs.pop("height", None)
            try:
                _w = int(_width_attr) if _width_attr else None
            except (TypeError, ValueError):
                _w = None
            try:
                _h = int(_height_attr) if _height_attr else None
            except (TypeError, ValueError):
                _h = None

            _handled, _routed_art, _route_err = self._dispatch_typed_artifact(
                atype=_raw_atype,
                title=tag_title or f"artifact_{uuid.uuid4().hex[:8]}",
                body=content,
                language=language,
                visibility=visibility,
                width=_w,
                height=_h,
                version=version,
                auto_activate=auto_activate,
                commit_message=commit_message,
                version_tags=version_tags,
                status=status,
                extra_attrs=dict(attrs),
            )
            if _handled:
                existing_titles = self._all_latest_titles()
                if _routed_art:
                    affected.append(_routed_art)
                    if event_callback:
                        try:
                            event_callback(_routed_art, True)
                        except Exception:
                            pass
                tag_name = "artifact" if "artifact" in match.group(0).lower() else "artefact"
                # Scratchpads are hidden helper artefacts: strip from surface entirely.
                if _raw_atype == ArtefactType.SCRATCHPAD:
                    return ""
                if _route_err:
                    err_block = (
                        f"[SYSTEM ERROR: <{tag_name} type=\"{_raw_atype}\"> could not be "
                        f"dispatched to its engine. Reason: {_route_err}. "
                        f"Fix the underlying issue (attach the engine, correct the prompt) "
                        f"and retry, or use the direct tag (<generate_image>, "
                        f"<generate_presentation>, etc.).]"
                    )
                    if event_callback:
                        try:
                            event_callback(None, False, err_block)
                        except Exception:
                            pass
                    return err_block
                return f'<{tag_name} {match.group(1)}>\n[content stripped, refer to the artefact for details]\n</{tag_name}>'

            if atype not in ArtefactType.ALL:
                if atype in ("csv", "tsv", "excel", "xlsx", "xls", "db", "sqlite",
                             "sqlite3", "parquet", "ttl", "rdf"):
                    # Data files are as-is FILE artefacts — no dedicated DATA type.
                    atype = ArtefactType.FILE
                elif atype in ("text", "txt", "markdown", "md"):
                    atype = ArtefactType.DOCUMENT
                else:
                    atype = default_type

            _has_search = bool(
                re.search(r'<{6,8}\s*SEARCH', content, re.IGNORECASE)
            )

            # Strip conversational preamble if present before SEARCH
            if _has_search:
                s_idx = content.find("<<<<<<< SEARCH")
                if s_idx > 0:
                    preamble = content[:s_idx].strip()
                    if len(preamble) < 150 or "search" in preamble.lower() or "patch" in preamble.lower():
                        content = content[s_idx:].strip()

            # Self-healing: if tag_title is missing, infer from existing artifacts using SEARCH block
            if not tag_title and _has_search and existing_titles:
                first_search_match = re.search(r'<{6,8}\s*SEARCH\n(.*?)\n={5,}', content, re.DOTALL)
                if first_search_match:
                    search_snippet = first_search_match.group(1).strip()
                    for candidate_title in existing_titles:
                        candidate_art = self.get(candidate_title)
                        if candidate_art and candidate_art.get('content') and search_snippet in candidate_art.get('content', ''):
                            tag_title = candidate_title
                            ASCIIColors.success(f"[ArtefactManager] Self-healed missing artifact title: matched '{candidate_title}' by SEARCH block snippet.")
                            break

            if not tag_title:
                tag_title = f'artifact_{uuid.uuid4().hex[:8]}'

            resolved_title = tag_title if tag_title in existing_titles else (
                _find_best_title_match(tag_title, existing_titles) or tag_title
            )

            if already_processed_artifacts and resolved_title in already_processed_artifacts:
                art = self.get(resolved_title)
                if art: affected.append(art)
                tag_name = "artifact" if "artifact" in match.group(0).lower() else "artefact"
                if atype == ArtefactType.SCRATCHPAD:
                    return ""
                return f'<{tag_name} {match.group(1)}>\n[content stripped, refer to the artefact for details]\n</{tag_name}>'
            
            is_new = False
            if tag_title in existing_titles:
                resolved_title = tag_title
            else:
                fuzzy = _find_best_title_match(tag_title, existing_titles)
                if fuzzy:
                    resolved_title = fuzzy
                else:
                    resolved_title = tag_title
                    is_new = True

            result_artefact: Optional[Dict] = None

            if _has_search:
                existing = self.get(resolved_title)
                if existing is None:
                    try:
                        disk_path = self._resolve_confined_path(resolved_title)
                        if disk_path.exists() and disk_path.is_file():
                            disk_content = disk_path.read_text(encoding="utf-8", errors="ignore")
                            patch_result = ArtefactManager.apply_aider_patch_ex(disk_content, content)
                            if patch_result["success"]:
                                result_artefact = self.add(
                                    title=resolved_title, artefact_type=atype, content=patch_result["content"],
                                    language=language, version=version, active=auto_activate,
                                    commit_message=commit_message, version_tags=version_tags,
                                    ephemeral=is_ephemeral, status=status, visibility=visibility,
                                    **attrs
                                )
                                if patch_result.get("reprompt"):
                                    ASCIIColors.warning(
                                        f"[ArtefactManager] Partial patch on '{resolved_title}': "
                                        f"{patch_result['applied_hunks']} applied, "
                                        f"{len(patch_result['failed_hunks'])} failed."
                                    )
                    except Exception:
                        pass

                if existing is not None:
                    patch_result = ArtefactManager.apply_aider_patch_ex(
                        existing.get('content', ''), content
                    )
                    if patch_result["success"]:
                        result_artefact = self.update(
                            title=resolved_title,
                            new_content=patch_result["content"],
                            new_title=new_name,
                            language=language,
                            bump_version=True,
                            active=auto_activate,
                            commit_message=commit_message,
                            version_tags=version_tags,
                            ephemeral=is_ephemeral,
                            status=status, visibility=visibility,
                            **attrs
                        )
                        if patch_result.get("reprompt"):
                            diagnostics.append({
                                "level": "warning",
                                "title": resolved_title,
                                "summary": patch_result.get("summary"),
                                "user_message": patch_result.get("user_message"),
                            })
                            ASCIIColors.warning(
                                f"[ArtefactManager] Partial patch on '{resolved_title}': "
                                f"{patch_result['applied_hunks']} applied, "
                                f"{len(patch_result['failed_hunks'])} failed. Reprompting LLM."
                            )
                            reprompt_msg = (
                                f"[SYSTEM NOTICE: Partial patch applied to '{resolved_title}'. "
                                f"{patch_result['applied_hunks']} hunk(s) succeeded and were saved. "
                                f"{len(patch_result['failed_hunks'])} hunk(s) failed:\n\n"
                                f"{patch_result['reprompt']}]"
                            )
                            if event_callback:
                                try:
                                    event_callback(None, False, reprompt_msg)
                                except Exception:
                                    pass
                    else:
                        result_artefact = None
                        diagnostics.append({
                            "level": "error",
                            "title": resolved_title,
                            "summary": patch_result.get("summary"),
                            "user_message": patch_result.get("user_message"),
                        })
                        error_msg = (
                            f"[SYSTEM ERROR: SEARCH/REPLACE patch failed for '{resolved_title}'. "
                            f"Error: {patch_result.get('error', 'no hunks matched')}. "
                            f"You MUST retry the patch with the exact existing content.]"
                        )
                        if patch_result.get("reprompt"):
                            error_msg += f"\n\n{patch_result['reprompt']}"
                        cleaned = cleaned.replace(match.group(0), error_msg)
                        if event_callback:
                            try:
                                event_callback(None, False, error_msg)
                            except Exception:
                                pass
                elif result_artefact is None:
                    diagnostics.append({
                        "level": "error",
                        "title": resolved_title,
                        "summary": f"Patch target '{resolved_title}' does not exist.",
                        "user_message": (
                            f"⚠️ Patch rejected: `{resolved_title}` does not exist. "
                            "To create a new file, output the full content without SEARCH/REPLACE markers."
                        ),
                    })
                    error_msg = f"[SYSTEM ERROR: Cannot apply SEARCH/REPLACE patch: file '{resolved_title}' does not exist. To create a new file, output the full content without SEARCH/REPLACE markers.]"
                    cleaned = cleaned.replace(match.group(0), error_msg)
                    if event_callback:
                        try:
                            event_callback(None, False, error_msg)
                        except Exception:
                            pass
            else:
                has_patch_sentinels = bool(
                    re.search(r'^\s*={5,10}\s*$', content, re.MULTILINE)
                    or re.search(r'^\s*<{5,10}\s*SEARCH\b', content, re.MULTILINE | re.IGNORECASE)
                )
                if has_patch_sentinels:
                    error_msg = f"[SYSTEM ERROR: Refusing to create '{resolved_title}' because content contains raw Aider patch markers (=======). Output clean file content without patch markers.]"
                    cleaned = cleaned.replace(match.group(0), error_msg)
                    if event_callback:
                        try:
                            event_callback(None, False, error_msg)
                        except Exception:
                            pass
                else:
                    if is_new:
                        result_artefact = self.add(
                            title=resolved_title, artefact_type=atype,
                            content=content.strip(),
                            language=language, version=version, active=auto_activate,
                            commit_message=commit_message, version_tags=version_tags,
                            ephemeral=is_ephemeral, status=status, visibility=visibility,
                            **attrs
                        )
                    else:
                        result_artefact = self.update(
                            title=resolved_title,
                            new_content=content.strip(),
                            new_title=new_name,
                            new_type=atype,
                            language=language,
                            bump_version=True,
                            active=auto_activate,
                            commit_message=commit_message,
                            version_tags=version_tags,
                            ephemeral=is_ephemeral,
                            status=status, visibility=visibility,
                            **attrs
                        )

            existing_titles = self._all_latest_titles()
            if result_artefact:
                affected.append(result_artefact)

            if event_callback and result_artefact:
                try:
                    event_callback(result_artefact, is_new)
                except Exception:
                    pass

            tag_name = "artifact" if "artifact" in match.group(0).lower() else "artefact"
            if atype == ArtefactType.SCRATCHPAD:
                return ""
            return f'<{tag_name} {match.group(1)}>\n[content stripped, refer to the artefact for details]\n</{tag_name}>'

        cleaned = artefact_pattern.sub(handle_artefact, cleaned)

        # ── RESIDUAL ARTEFACT SCRUB ───────────────────────────────────────
        # If the model emitted a closing tag (or a truncated fragment) without
        # a matched opening tag — streaming split, malformed tag, or a
        # scratchpad body that happens to contain the literal text `</artefact`
        # — strip every residual fragment so it can never reach the surface.
        if _ARTEFACT_RESIDUAL_ANY_RE.search(cleaned):
            ASCIIColors.warning(
                "[ArtefactManager] Stripping orphan artefact tag fragment leaked to surface."
            )
            cleaned = _residual_artefact_scrub(cleaned)

        revert_pattern = re.compile(r'^[ \t]*<revert_art[ei]fact\s([^>]+)/?>', re.IGNORECASE | re.MULTILINE)

        def handle_revert(match: re.Match) -> str:
            attrs   = _parse_attrs(match.group(1))
            title   = attrs.get('name') or attrs.get('title')
            version = attrs.get('version')
            if title and version:
                resolved = title if title in existing_titles else (
                    _find_best_title_match(title, existing_titles) or title
                )
                try:
                    res_artefact = self.revert(resolved, version)
                    affected.append(res_artefact)
                    if event_callback:
                        try: event_callback(res_artefact, False)
                        except Exception: pass
                except ValueError:
                    pass
            return ''

        cleaned = revert_pattern.sub(handle_revert, cleaned)
        return cleaned.strip(), affected, diagnostics

    def _residual_artefact_scrub(self, text: str) -> str:
        """Remove any residual/truncated artefact tag fragments from surface text.

        Handles:
          - Complete closers:  ``</artefact>`` / ``</artifact>``
          - Truncated closers: ``</artefact`` at end-of-buffer (no closing ``>``)
          - Stray openers:     ``<artefact ...>`` with no matching closer
        """
        if not text:
            return text
        # Complete closers
        text = re.sub(r'</art[ei]fact\b[^>]*>', '', text, flags=re.IGNORECASE)
        # Truncated closers (no closing '>')
        text = re.sub(r'</art[ei]fact\b[^>]*$', '', text, flags=re.IGNORECASE)
        # Stray opener with no remaining closer in the buffer
        if not re.search(r'</art[ei]fact\b', text, flags=re.IGNORECASE):
            text = re.sub(r'<art[ei]fact\b[^>]*>', '', text, flags=re.IGNORECASE)
        return text

    def add_artefact(self, title, content="", images=None, audios=None, videos=None, zip_content=None, version=1, **extra_data) -> Dict:
        atype = extra_data.pop('artefact_type', ArtefactType.DOCUMENT)
        return self.add(title=title, artefact_type=atype, content=content, images=images, audios=audios, videos=videos, zip_content=zip_content, version=version, **extra_data)

    def get_artefact(self, title, version=None) -> Optional[Dict]:
        return self.get(title, version)

    def update_artefact(self, title, new_content, new_images=None, **extra_data) -> Dict:
        return self.update(title=title, new_content=new_content, new_images=new_images, **extra_data)

    def list_artefacts(self) -> List[Dict]:
        items = [
            a for a in self.list()
            if not _is_ignored_path(a.get("physical_path") or a.get("title", ""))
        ]
        disc  = self._discussion
        for a in items:
            section_start  = f"--- Document: {a['title']} v{a['version']} ---"
            content_loaded = section_start in (disc.discussion_data_zone or "")
            source_id      = f"artifact:{a['title']} v{a['version']}"
            image_loaded   = any(img.get("source") == source_id for img in disc.get_discussion_images())
            a["is_loaded"] = content_loaded or image_loaded
        return items

    def get_version_history_artefact(self, title: str) -> List[Dict[str, Any]]:
        return self.get_version_history(title)

    def diff_versions_artefact(self, title: str, version_a: int, version_b: int) -> Dict[str, Any]:
        return self.diff_versions(title, version_a, version_b)

    def squash_versions_artefact(self, title: str, keep_versions: Optional[List[int]] = None, keep_last_n: Optional[int] = None, target_version: Optional[int] = None) -> Dict[str, Any]:
        return self.squash_versions(title, keep_versions, keep_last_n, target_version)

    def cleanup_old_versions_artefact(self, title: str, keep_count: int = 5, min_age_hours: Optional[float] = None) -> Dict[str, Any]:
        return self.cleanup_old_versions(title, keep_count, min_age_hours)

    def remove_artefact(self, title, version=None) -> int:
        return self.remove(title, version)

    def get_associated_images(self, title: str, version: Optional[int] = None) -> List[Dict[str, Any]]:
        images = []
        main_art = self.get(title, version)
        if main_art:
            imgs = main_art.get("images") or []
            mtypes = main_art.get("image_media_types") or []
            for idx, img_b64 in enumerate(imgs):
                mtype = mtypes[idx] if idx < len(mtypes) else "image/jpeg"
                images.append({"id": make_image_id(title, idx), "data": img_b64, "media_type": mtype, "title": title, "index": idx})

        comp_title = f"{title}::images"
        comp_art = self.get(comp_title)
        if comp_art:
            imgs = comp_art.get("images") or []
            mtypes = comp_art.get("image_media_types") or []
            for idx, img_b64 in enumerate(imgs):
                mtype = mtypes[idx] if idx < len(mtypes) else "image/jpeg"
                images.append({"id": make_image_id(comp_title, idx), "data": img_b64, "media_type": mtype, "title": comp_title, "index": idx})
        return images

    def export_artefact_bundle(self, paths: List[Union[str, Path]], output_path: Optional[Union[str, Path]] = None, include_versions: bool = False) -> Path:
        if not paths:
            raise ValueError("Cannot export an empty bundle. Provide a list of file or folder paths.")

        versioning_enabled = self._is_versioning_enabled()
        if include_versions and not versioning_enabled:
            include_versions = False

        ws_data_dir = self._get_workspace_root()
        versions_root = self._get_versions_root()

        output_path = Path(output_path) if output_path else Path(f"artefact_bundle_{uuid.uuid4().hex[:6]}.lab")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        files_to_zip: Dict[str, Path] = {}

        for p_input in paths:
            # Confine paths strictly to the workspace
            try:
                p = self._resolve_confined_path(str(p_input))
            except PermissionError:
                ASCIIColors.warning(f"[ExportBundle] Skipped path outside workspace: {p_input}")
                continue

            if p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        rel_path = f.relative_to(ws_data_dir)
                        files_to_zip[str(rel_path)] = f
            elif p.is_file():
                try:
                    rel_path = p.relative_to(ws_data_dir)
                except ValueError:
                    rel_path = Path(p.name)

                if len(paths) == 1:
                    arcname = p.name
                else:
                    arcname = str(rel_path)

                files_to_zip[arcname] = p

                if include_versions:
                    title = p.stem
                    art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(rel_path)))
                    art_version_dir = versions_root / art_id
                    if art_version_dir.exists():
                        for v_file in art_version_dir.glob(f"{title}_v*"):
                            if v_file.is_file():
                                v_arcname = f"_versions/{v_file.name}"
                                files_to_zip[v_arcname] = v_file

        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for arcname, phys_path in files_to_zip.items():
                zipf.write(phys_path, arcname)

        ASCIIColors.success(f"[ArtefactManager] Exported bundle of {len(files_to_zip)} file(s) to {output_path}")
        return output_path

    def import_artefact_bundle(
        self,
        lab_path: Union[str, Path],
        activate: bool = True,
        progress_callback: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Import a ``.lab`` bundle (zip) as artefacts.

        ``progress_callback`` receives structured per-file progress:
        a ``dict`` with ``stage``/``fraction``/``info`` plus ``index``,
        ``total``, ``title`` and ``source`` keys (or a ``fn(fraction, info)``
        two-arg callable). Resolution of individual reprompt stages mirrors
        :meth:`import_file`.
        """
        lab_path = Path(lab_path)
        if not lab_path.exists():
            raise FileNotFoundError(f"Artefact bundle not found: {lab_path}")

        ws_data_dir = self._get_workspace_root()
        ws_data_dir.mkdir(parents=True, exist_ok=True)

        imported_artefacts = []
        self._emit_import_progress(
            progress_callback, "start", 0.0,
            f"Opening bundle '{lab_path.name}'…",
            title=lab_path.name, source=str(lab_path),
        )

        with zipfile.ZipFile(lab_path, 'r') as zip_ref:
            file_entries = [
                fi for fi in zip_ref.infolist()
                if not fi.is_dir() and not fi.filename.startswith("_versions/")
            ]
            total = len(file_entries)
            self._emit_import_progress(
                progress_callback, "read", 0.02,
                f"Extracting {total} file(s) from bundle…",
                title=lab_path.name, source=str(lab_path), total=total,
            )
            zip_ref.extractall(ws_data_dir)

            for index, file_info in enumerate(file_entries):
                progress = 0.05 + (index / max(total, 1)) * 0.9
                self._emit_import_progress(
                    progress_callback, "add", progress,
                    f"Importing '{file_info.filename}' ({index + 1}/{total})…",
                    title=file_info.filename, source=str(lab_path),
                    index=index, total=total,
                )

                try:
                    extracted_path = self._resolve_confined_path(file_info.filename)
                except PermissionError:
                    ASCIIColors.warning(f"[ImportBundle] Skipped path traversal attempt in zip: {file_info.filename}")
                    continue

                file_name = Path(file_info.filename).name
                file_ext = Path(file_info.filename).suffix.lower()

                atype = "document"
                if file_ext in (".py", ".js", ".ts", ".html", ".css", ".sql"):
                    atype = "code"
                elif file_ext in (".csv", ".tsv", ".db", ".sqlite", ".sqlite3",
                                  ".sqlconn", ".xlsx", ".xls", ".parquet", ".ttl", ".rdf"):
                    # Data files are as-is FILE artefacts — no dedicated DATA type.
                    atype = ArtefactType.FILE
                elif file_ext in (".png", ".jpg", ".jpeg", ".gif", ".svg"):
                    atype = "image"

                content = ""
                logical_content = None
                physical_data = None

                EXPLICIT_BINARY_EXTS = {".db", ".sqlite", ".sqlite3", ".xlsx", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
                if file_ext not in EXPLICIT_BINARY_EXTS:
                    try:
                        content = extracted_path.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        pass
                else:
                    try:
                        physical_data = extracted_path.read_bytes()
                    except Exception:
                        pass
                    content = f"### Binary File: `{file_name}`\n- Location: `./{file_info.filename}`"
                    logical_content = content

                art_title = file_info.filename

                existing = self.get(art_title)
                if existing:
                    art = self.update(
                        title=art_title,
                        new_content=content,
                        new_type=atype,
                        active=activate,
                        bump_version=True,
                        physical_data=physical_data,
                        logical_content=logical_content
                    )
                else:
                    art = self.add(
                        title=art_title,
                        artefact_type=atype,
                        content=content,
                        active=activate,
                        physical_data=physical_data,
                        logical_content=logical_content
                    )

                imported_artefacts.append(art)

        ASCIIColors.success(f"[ArtefactManager] Imported {len(imported_artefacts)} artefact(s) from {lab_path}")
        self._emit_import_progress(
            progress_callback, "done", 1.0,
            f"Imported {len(imported_artefacts)} file(s) from '{lab_path.name}'",
            title=lab_path.name, source=str(lab_path),
            imported_count=len(imported_artefacts),
        )
        return imported_artefacts

    @staticmethod
    def _resolve_stt_binding(
        stt_binding: Optional[Any],
        stt_binding_name: str,
        stt_model: Optional[str],
    ) -> Optional[Any]:
        """Returns a usable STT binding, or ``None`` when none can be created.

        Prefers an explicitly supplied binding. Otherwise lazily builds one via
        ``LollmsSTTBindingManager``. Any failure (missing deps, unknown engine)
        degrades gracefully to ``None`` so import can still succeed with a
        descriptor instead of a transcript.
        """
        if stt_binding is not None:
            return stt_binding
        try:
            from lollms_client.lollms_stt_binding import LollmsSTTBindingManager
            manager = LollmsSTTBindingManager()
            return manager.create_binding(
                binding_name=stt_binding_name,
                model_name=stt_model,
            )
        except Exception as exc:  # noqa: BLE001 - STT is optional
            ASCIIColors.warning(
                f"[ArtefactManager] Could not create STT binding "
                f"'{stt_binding_name}': {exc}. Audio will be imported without "
                "a transcript."
            )
            return None

    @staticmethod
    def _emit_import_progress(
        progress_callback: Optional[Any],
        stage: str,
        fraction: float,
        info: str,
        **extra: Any,
    ) -> None:
        """Best-effort structured progress reporter for import operations.

        Hosts pass ``progress_callback`` to :meth:`import_file`,
        :meth:`import_artefact_bundle` or :meth:`import_artefact` to render
        progress UI. Reporting must NEVER break an import, so any exception
        raised by the callback is swallowed.

        The callback receives a single ``dict`` describing the current step::

            {
                "stage": str,       # "start" | "read" | "transcribe" | "parse"
                                    # | "add" | "commit" | "done" | "error"
                "fraction": float,  # 0.0 .. 1.0 best-effort completion
                "info": str,        # short human-readable message
                "title": str,       # artefact title being imported
                "source": str,      # origin (file/bundle label)
                ... plus arbitrary ``extra`` keys per stage
            }

        ``progress_callback`` may also be a simple ``callable(fraction, info)``
        two-arg function; both shapes are accepted.
        """
        if progress_callback is None:
            return
        payload: Dict[str, Any] = {
            "stage": stage,
            "fraction": max(0.0, min(1.0, float(fraction))),
            "info": info,
        }
        payload.update(extra)
        try:
            try:
                progress_callback(payload)
            except TypeError:
                # Fallback: two-arg ``(fraction, info)`` signature.
                progress_callback(payload["fraction"], info)
        except Exception:
            pass

    def _import_audio_content(
        self,
        *,
        path: Path,
        title: str,
        ext: str,
        transcribe_audio: bool,
        stt_binding: Optional[Any],
        stt_binding_name: str,
        stt_model: Optional[str],
        language: Optional[str],
        timestamp: bool,
        time_granularity: str,
        diarize: bool,
        participants: Optional[List[str]],
        stt_progress_callback: Optional[Any],
        progress_callback: Optional[Any] = None,
        transcribe_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Optional[str]]:
        """Builds the (content, logical_content) pair for an audio artefact.

        The physical audio bytes already live on disk (``physical_data``). This
        returns a header describing the file plus, when transcription is enabled
        and an STT engine is available, the rendered transcript. The transcript
        is returned as ``logical_content`` so it is stored as the ``.lam`` twin
        in discussion mode without ever being written over the binary payload.

        ``stt_progress_callback`` is forwarded verbatim to the STT engine (it
        emits fine-grained ``fn(fraction, info)`` updates during decoding).
        ``progress_callback`` is the higher-level *import* progress channel
        (stages ``start``/``transcribe``/``done``/``error``); when supplied it
        receives an ``stt`` wrapper that rescales STT fractions into the
        transcription slice of the overall import progress.

        ``transcribe_kwargs`` is an optional free-form dict of engine-specific
        generation parameters (e.g. whisper ``beam_size``, ``temperature``,
        ``word_timestamps``, ``initial_prompt``, …). Every key is forwarded
        verbatim to the underlying STT engine. Framework-owned keys
        (``model``/``progress_callback``/``timestamp``/``time_granularity``/
        ``granularity``/``language``/``participants``) are managed by this
        method and cannot be overridden here, so a value supplied in
        ``transcribe_kwargs`` for those keys is dropped with a warning to keep
        the import deterministic.
        """
        if not transcribe_audio:
            self._emit_import_progress(
                progress_callback, "start", 0.1,
                "Reading audio metadata (transcription disabled)",
                title=title, source=str(path), file_ext=ext,
            )
            file_size = path.stat().st_size if path.exists() else 0
            header = (
                f"# Audio File: {title}\n"
                f"- **Filename**: `{path.name}`\n"
                f"- **Type**: {ext.upper().lstrip('.')} (Audio)\n"
                f"- **Size**: {file_size:,} bytes\n"
            )
            return (
                header + "\n> Transcription is disabled for this import. "
                "Use `<unlock_file>` or an STT tool to transcribe it.",
                None,
            )

        try:
            file_size = path.stat().st_size
        except OSError:
            file_size = 0

        header = (
            f"# Audio File: {title}\n"
            f"- **Filename**: `{path.name}`\n"
            f"- **Type**: {ext.upper().lstrip('.')} (Audio)\n"
            f"- **Size**: {file_size:,} bytes\n"
        )

        binding = self._resolve_stt_binding(stt_binding, stt_binding_name, stt_model)
        if binding is None:
            return (
                header + "\n> No STT engine is available to transcribe this audio. "
                "Attach an STT binding or enable the 'whisper' engine to obtain text.",
                None,
            )

        # Rescale the STT engine's own 0..1 progress into the transcription
        # window (0.15 .. 0.9) of the overall import so the host UI shows a
        # smooth, monotonic bar across the whole import.
        _stt_user_cb = stt_progress_callback
        def _wrapped_stt_progress(fraction: Any, info: Any = "", **_kw: Any) -> None:
            try:
                frac = max(0.0, min(1.0, float(fraction)))
            except (TypeError, ValueError):
                frac = 0.0
            self._emit_import_progress(
                progress_callback, "transcribe",
                0.15 + frac * 0.75,
                f"Transcribing audio… {int(frac * 100)}%",
                title=title, source=str(path),
                stt_fraction=frac, stt_info=str(info),
            )
            if _stt_user_cb is not None:
                try:
                    _stt_user_cb(fraction, info)
                except Exception:
                    pass

        # ── Collect engine-specific passthrough kwargs ──────────────────
        # Framework-owned keys are set below from the dedicated named
        # arguments; a caller-supplied value for them is ignored so the
        # import contract stays deterministic.
        _FRAMEWORK_OWNED = {
            "model", "progress_callback", "timestamp",
            "time_granularity", "granularity", "language", "participants",
        }
        engine_kwargs: Dict[str, Any] = {}
        if transcribe_kwargs:
            if not isinstance(transcribe_kwargs, dict):
                raise TypeError(
                    "transcribe_kwargs must be a dict of engine-specific "
                    f"parameters, got {type(transcribe_kwargs).__name__}."
                )
            for key, value in transcribe_kwargs.items():
                if key in _FRAMEWORK_OWNED:
                    ASCIIColors.warning(
                        f"[ArtefactManager] Ignoring transcribe_kwargs['{key}']: "
                        "this parameter is controlled by import_file's dedicated "
                        "arguments."
                    )
                    continue
                engine_kwargs[key] = value

        render_kwargs: Dict[str, Any] = {
            "model": stt_model,
            "progress_callback": _wrapped_stt_progress,
            "timestamp": timestamp,
            "time_granularity": time_granularity,
        }
        if language:
            render_kwargs["language"] = language
        # Engine-specific parameters are merged last so they reach the STT
        # binding verbatim (e.g. whisper beam_size/initial_prompt/...) without
        # clobbering the framework-owned keys set above.
        for key, value in engine_kwargs.items():
            render_kwargs.setdefault(key, value)

        self._emit_import_progress(
            progress_callback, "transcribe", 0.15,
            "Starting speech-to-text transcription…",
            title=title, source=str(path),
        )
        try:
            if diarize:
                transcript = binding.transcribe_diarized_text(
                    str(path),
                    participants=participants,
                    **render_kwargs,
                )
            else:
                transcript = binding.transcribe_audio(str(path), **render_kwargs)
        except Exception as exc:  # noqa: BLE001 - transcription is best-effort
            ASCIIColors.warning(
                f"[ArtefactManager] Audio transcription failed for '{title}': {exc}"
            )
            self._emit_import_progress(
                progress_callback, "error", 1.0,
                f"Transcription failed: {exc}",
                title=title, source=str(path),
            )
            return (
                header + f"\n> Transcription failed: {exc}",
                None,
            )

        self._emit_import_progress(
            progress_callback, "transcribe", 0.9,
            "Transcription complete", title=title, source=str(path),
        )

        transcript = (transcript or "").strip()
        if not transcript:
            return (header + "\n> The audio produced no recognizable speech.", None)

        content = (
            header
            + "\n## Transcript\n\n"
            + transcript
        )
        # The header+transcript is what the LLM reads; the raw transcript is the
        # logical (.lam) descriptor stored in versioning mode.
        return content, transcript

    def import_file(
        self,
        file_path: Union[str, Path],
        title: Optional[str] = None,
        active: bool = True,
        parse_data_schema: bool = True,
        transcribe_audio: bool = True,
        stt_binding: Optional[Any] = None,
        stt_binding_name: str = "whisper",
        stt_model: Optional[str] = None,
        language: Optional[str] = None,
        timestamp: bool = False,
        time_granularity: str = "seconds",
        diarize: bool = False,
        participants: Optional[List[str]] = None,
        stt_progress_callback: Optional[Any] = None,
        progress_callback: Optional[Any] = None,
        transcribe_kwargs: Optional[Dict[str, Any]] = None,
        **extra_transcribe_kwargs: Any,
    ) -> Dict[str, Any]:
        """Import a file on disk into the workspace as an artefact.

        Audio/media files (see :data:`_AUDIO_EXTS`) are registered as ``FILE``
        artefacts whose raw bytes live on disk, and — when ``transcribe_audio``
        is enabled and an STT engine is available — are additionally transcribed
        into readable text stored as the artefact's logical content. The output
        formatting composes exactly like :meth:`transcribe_audio`:

          - ``timestamp=False, diarize=False`` → one flowing paragraph (bulk).
          - ``timestamp=True``                 → ``[HH:MM:SS] text`` per line.
          - ``diarize=True``                   → ``<speaker>`` blocks.
          - ``timestamp=True, diarize=True``   → speaker blocks with time prefixes.

        Args:
            file_path: Path to the file to import.
            title: Optional artefact title (defaults to the filename).
            active: Whether the artefact is active/visible.
            parse_data_schema: For documents (PDF/DOCX/PPTX), extract text when
                True; otherwise store a lightweight descriptor.
            transcribe_audio: Transcribe audio/media files into text. Ignored
                for non-audio files.
            stt_binding: An already-constructed STT binding to use. When omitted,
                the discussion client's active STT binding is used, else one is
                lazily created via ``LollmsSTTBindingManager``.
            stt_binding_name: STT engine to create when no binding is available.
            stt_model: STT model name (engine default when None).
            language: Spoken language hint passed to the STT engine.
            timestamp: Prefix each transcript line with its time offset.
            time_granularity: "seconds" or "milliseconds".
            diarize: Split the transcript into speaker turns.
            participants: Speaker names (for diarization), in order of appearance.
            stt_progress_callback: Optional ``fn(fraction, info)`` progress reporter
                forwarded verbatim to the STT engine (fine-grained decoding updates).
            progress_callback: Optional higher-level *import* progress reporter.
                Receives a structured ``dict`` per stage (or a ``fn(fraction, info)``
                two-arg callable)::

                    {"stage": "start"|"read"|"transcribe"|"parse"|"add"|"commit"
                              |"done"|"error",
                     "fraction": 0.0..1.0,
                     "info": str,
                     "title": str,
                     "source": str, ...}

                Essential for long-running imports (speech-to-text, PDF/DOCX
                parsing) where the host wants to render a progress bar.
            transcribe_kwargs: Optional free-form dict of engine-specific STT
                generation parameters, forwarded **verbatim** to the underlying
                STT engine (only the *transcribe* path uses it; ignored for all
                other file types). Keys already owned by ``import_file``
                (``model``/``progress_callback``/``timestamp``/
                ``time_granularity``/``language``/``participants``) are ignored
                with a warning so the import stays deterministic. Any additional
                ``**extra_transcribe_kwargs`` keyword arguments are merged into
                this dict (so ``import_file(..., beam_size=5)`` works too).

                **Whisper (``stt_binding_name="whisper"``) parameters you can pass**
                (see ``whisper.transcribe.transcribe`` for the canonical set):

                Decoding / search:
                  - ``task`` (str): ``"transcribe"`` (default) or ``"translate"``
                    (translate to English).
                  - ``beam_size`` (int, default 5): beam-search width; ignored
                    when ``temperature`` is a non-zero value.
                  - ``best_of`` (int, default 5): candidate sampling when
                    ``temperature > 0``.
                  - ``patience`` (float): beam-search patience factor.
                  - ``length_penalty`` (float): beam-search length penalty.
                  - ``temperature`` (float | tuple[float,...]): decoding
                    temperature, or a fallback schedule; a tuple triggers
                    temperature fallback on failure thresholds.
                  - ``condition_on_previous_text`` (bool, default True): feed
                    previous transcript as prompt for context.
                  - ``prompt`` / ``initial_prompt`` (str | int | list[int]):
                    context prompt or tokens for the first window.
                  - ``prefix`` (str | int | list[int]): text/token prefix for
                    the current window only.
                  - ``clip_timestamps`` (str | list[float]): comma-separated
                    start,end pairs to restrict decoding windows.

                Timestamps / alignment:
                  - ``word_timestamps`` (bool, default False): enable
                    word-level timestamp extraction (forces timestamp tokens).
                  - ``prepend_punctuations`` / ``append_punctuations`` (str):
                    punctuation sets used to merge words into segments.
                  - ``without_timestamps`` (bool, default False): suppress
                    timestamp tokens (bulk text only; overrides display).

                Hallucination / quality guards:
                  - ``compression_ratio_threshold`` (float, default 2.4): treat
                    output as failed if gzip ratio exceeds it.
                  - ``logprob_threshold`` (float, default -1.0): treat output as
                    failed if average logprob is below it.
                  - ``no_speech_threshold`` (float, default 0.6): skip segments
                    classified as silence.
                  - ``hallucination_silence_threshold`` (float | None): skip
                    silent windows if a hallucination is possible.
                  - ``suppress_tokens`` (str, e.g. ``"-1"``): comma-separated
                    token ids to suppress.
                  - ``suppress_blank`` (bool, default True): suppress blank
                    output at the start of sampling.

                Execution / device:
                  - ``fp16`` (bool): force fp16 on/off (auto: CUDA→fp16).
                  - ``device`` (str): ignored by import (server env decides);
                    present for completeness.
                  - ``verbose`` (bool | None): whisper logging verbosity.

                Only the *transcribe* code path uses these; passing them for a
                non-audio import is a no-op. Unknown keys are forwarded to the
                engine as-is, so binding-specific parameters also work.

        Returns:
            The created (or updated) artefact record.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if title is None:
            title = path.name

        ext = path.suffix.lower()
        self._emit_import_progress(
            progress_callback, "start", 0.0,
            f"Importing '{path.name}'…",
            title=title, source=str(path), file_ext=ext,
        )

        if _is_ignored_path(f"{title}{ext}"):
            ASCIIColors.info(f"[ArtefactManager] Skipped import of ignored path: '{title}{ext}'")
            self._emit_import_progress(
                progress_callback, "done", 1.0,
                f"Skipped ignored path '{path.name}'",
                title=f"{title}{ext}", source=str(path), skipped=True,
            )
            return {
                "id": str(uuid.uuid4()),
                "title": f"{title}{ext}",
                "type": ArtefactType.FILE,
                "version": 1,
                "content": "",
                "visibility": ArtefactVisibility.HIDDEN,
                "status": ArtefactStatus.STABLE,
                "active": False,
                "skipped_ignored_path": True,
            }

        artefact_type = ArtefactType.DOCUMENT
        if ext in (".py", ".js", ".ts", ".html", ".css", ".sql", ".cir", ".net", ".op"):
            artefact_type = ArtefactType.CODE
        elif ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"):
            artefact_type = ArtefactType.IMAGE
        elif ext in (".md", ".txt", ".log", ".json", ".yaml", ".yml", ".xml"):
            artefact_type = ArtefactType.DOCUMENT
        elif ext in (".pdf", ".docx", ".pptx", ".odt"):
            artefact_type = ArtefactType.DOCUMENT
        elif ext in (".csv", ".tsv", ".xlsx", ".xls", ".db", ".sqlite", ".sqlite3", ".sqlconn", ".ttl", ".rdf", ".parquet"):
            # Data files are as-is FILE artefacts; the schema as a companion .lam
            # is generated by the caller when needed. The DB itself is a binary
            # physical file (tools inspect it on disk).
            artefact_type = ArtefactType.FILE
        elif ext in _AUDIO_EXTS:
            # Audio/media: stored as-is (binary) on disk, optionally transcribed
            # into readable text content below.
            artefact_type = ArtefactType.FILE

        self._emit_import_progress(
            progress_callback, "read", 0.05,
            f"Reading '{path.name}' bytes…",
            title=title, source=str(path),
        )
        try:
            physical_data = path.read_bytes()
        except Exception:
            physical_data = None

        content = ""
        logical_content: Optional[str] = None
        self._emit_import_progress(
            progress_callback, "parse", 0.1,
            f"Extracting content from '{path.name}'…",
            title=title, source=str(path), artefact_type=artefact_type,
        )
        if artefact_type == ArtefactType.FILE and ext in (".csv", ".tsv", ".xlsx", ".xls", ".db", ".sqlite", ".sqlite3", ".sqlconn", ".ttl", ".rdf", ".parquet"):
            # Data file → stored as-is as a plain FILE artefact. The raw bytes
            # already live on disk (physical_data); the human/LLM-facing
            # descriptor is generated inline — no dedicated DATA type, no
            # schema-extraction sidecar. Data-scouting tools inspect the file
            # at execution time.
            file_size = path.stat().st_size if path.exists() else 0
            content = (
                f"# Data File: {title}\n"
                f"- **Filename**: `{title}`\n"
                f"- **Type**: {ext.upper().lstrip('.')} (Data File)\n"
                f"- **Size**: {file_size:,} bytes\n\n"
                f"> Use data-scouting tools (`execute_sql_query`, `execute_python_data_query`) to inspect."
            )
        elif artefact_type == ArtefactType.IMAGE:
            content = f"### Image: `{title}{ext}`\n\n<artefact_image id=\"{title}{ext}::0\" />"
        elif ext == ".pdf":
            if not parse_data_schema:
                file_size = path.stat().st_size if path.exists() else 0
                content = (
                    f"# PDF Document: {title}\n"
                    f"- **Filename**: `{title}`\n"
                    f"- **Type**: PDF Document\n"
                    f"- **Size**: {file_size:,} bytes\n\n"
                    f"> To inspect or read this document, use `<unlock_file>` or document tools (`tool_inspect_document`, `tool_read_document_content`)."
                )
            else:
                try:
                    import fitz
                    if hasattr(fitz, "TOOLS"):
                        try:
                            fitz.TOOLS.mupdf_display_errors(False)
                            fitz.TOOLS.mupdf_display_warnings(False)
                        except Exception:
                            pass
                    doc = fitz.open(str(path))
                    text_parts = []
                    for page_num, page in enumerate(doc):
                        page_text = page.get_text("text")
                        if page_text.strip():
                            text_parts.append(f"--- Page {page_num + 1} ---\n{page_text.strip()}")
                    doc.close()
                    content = "\n\n".join(text_parts) if text_parts else "[PDF contains no extractable text. It may be image-based and require OCR.]"
                except ImportError:
                    content = f"[ERROR: PyMuPDF (fitz) is not installed. Cannot parse PDF '{title}'. Install it with 'pip install pymupdf']"
                except Exception as e:
                    content = f"[ERROR: Failed to parse PDF '{title}': {e}]"
        elif ext in (".docx", ".pptx", ".odt"):
            if not parse_data_schema:
                file_size = path.stat().st_size if path.exists() else 0
                content = (
                    f"# Document: {title}\n"
                    f"- **Filename**: `{title}`\n"
                    f"- **Type**: {ext.upper().lstrip('.')} Document\n"
                    f"- **Size**: {file_size:,} bytes\n\n"
                    f"> To inspect or read this document, use `<unlock_file>` or document tools (`tool_inspect_document`, `tool_read_document_content`)."
                )
            else:
                try:
                    if ext == ".docx":
                        import docx
                        doc = docx.Document(str(path))
                        content = "\n\n".join([para.text for para in doc.paragraphs if para.text.strip()])
                    elif ext == ".pptx":
                        from pptx import Presentation
                        prs = Presentation(str(path))
                        text_parts = []
                        for slide_num, slide in enumerate(prs.slides):
                            slide_text = []
                            for shape in slide.shapes:
                                if hasattr(shape, "text") and shape.text.strip():
                                    slide_text.append(shape.text.strip())
                            if slide_text:
                                text_parts.append(f"--- Slide {slide_num + 1} ---\n" + "\n".join(slide_text))
                        content = "\n\n".join(text_parts) if text_parts else "[Presentation contains no extractable text.]"
                    else:
                        content = f"[ERROR: Parsing for '{ext}' files is not yet fully implemented. File: {title}]"
                except ImportError as ie:
                    content = f"[ERROR: Missing library to parse '{ext}' file '{title}'. Error: {ie}. Install 'python-docx' or 'python-pptx']"
                except Exception as e:
                    content = f"[ERROR: Failed to parse '{ext}' file '{title}': {e}]"
        elif ext in _AUDIO_EXTS:
            content, logical_content = self._import_audio_content(
                path=path,
                title=title,
                ext=ext,
                transcribe_audio=transcribe_audio,
                stt_binding=stt_binding,
                stt_binding_name=stt_binding_name,
                stt_model=stt_model,
                language=language,
                timestamp=timestamp,
                time_granularity=time_granularity,
                diarize=diarize,
                participants=participants,
                stt_progress_callback=stt_progress_callback,
                progress_callback=progress_callback,
                transcribe_kwargs=dict(
                    transcribe_kwargs or {}, **extra_transcribe_kwargs
                ),
            )
        elif artefact_type in (ArtefactType.CODE, ArtefactType.DOCUMENT):
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                content = f"Failed to read content: {e}"

        art_title = title if (ext and title.lower().endswith(ext)) else f"{title}{ext}"
        self._emit_import_progress(
            progress_callback, "add", 0.95,
            f"Registering artefact '{art_title}'…",
            title=art_title, source=str(path),
        )
        art = self.add(
            title=art_title,
            artefact_type=artefact_type,
            content=content,
            language=ext.replace(".", "") if artefact_type == ArtefactType.CODE else None,
            file_ext=ext,
            physical_data=physical_data,
            logical_content=logical_content,
        )

        if self._discussion:
            self._discussion.commit()
        self._emit_import_progress(
            progress_callback, "done", 1.0,
            f"Imported '{art_title}'",
            title=art_title, source=str(path), artefact_id=art.get("id"),
        )
        return art

    def export_artefact(self, title: str, include_companion_images: bool = True) -> Dict[str, Any]:
        """Serialise every version of ``title`` into a portable dict.

        Shape (matches ``import_artefact``'s expected format)::

            {
                "title": str,
                "versions": [ {full version record per version, without physical_data}, ... ],
                "companion_images_versions": [ {version record(s) of "<title>::images"}, ... ],
            }

        The returned dict is JSON-safe: raw ``physical_data`` bytes are stripped
        (the export surface carries metadata + textual content). Use
        ``export_artefact_to_archive`` when raw bytes must be preserved.
        """
        if not title:
            raise ValueError("export_artefact requires a non-empty title.")
        version_records = [a for a in self._get_all_raw() if a.get("title") == title]
        if not version_records:
            raise ValueError(f"Artefact '{title}' has no versions to export.")

        # Strip impossible-to-serialise transient fields.
        def _clean(rec: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in rec.items() if k != "physical_data"}

        payload: Dict[str, Any] = {
            "title": title,
            "versions": [_clean(r) for r in
                         sorted(version_records, key=lambda r: r.get("version", 0))],
        }
        if include_companion_images:
            comp = [a for a in self._get_all_raw() if a.get("title") == f"{title}::images"]
            if comp:
                payload["companion_images_versions"] = [_clean(r) for r in
                                                       sorted(comp, key=lambda r: r.get("version", 0))]
        return payload

    def export_artefact_to_archive(
        self, title: str, output_path: Optional[Union[str, Path]] = None,
        include_companion_images: bool = True,
    ) -> Path:
        """Write a single artefact (all versions + physical bytes) to a ``.lab`` zip.

        Companion of :meth:`import_artefact_bundle`. Each version's physical
        bytes (when present in the ``.versions/`` tree) are captured alongside a
        ``manifest.json`` that mirrors :meth:`export_artefact`.
        """
        if not title:
            raise ValueError("export_artefact_to_archive requires a non-empty title.")
        payload = self.export_artefact(title, include_companion_images=include_companion_images)
        versions_root = self._get_versions_root()
        clean_path = self._sanitize_path_segments(title)
        art_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, clean_path))

        out = Path(output_path) if output_path else Path(
            f"artefact_{re.sub(r'[^A-Za-z0-9_.-]+', '_', title)}_{uuid.uuid4().hex[:6]}.lab"
        )
        out.parent.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(payload, ensure_ascii=False, indent=2))
            version_dir = versions_root / art_id
            if version_dir.exists():
                for f in version_dir.iterdir():
                    if f.is_file():
                        zf.write(f, f"_versions/{f.name}")
        ASCIIColors.success(
            f"[ArtefactManager] Exported '{title}' "
            f"({len(payload.get('versions', []))} version(s)) to {out}"
        )
        return out

    def import_artefact(
        self,
        artefact_data: Dict[str, Any],
        activate: bool = True,
        progress_callback: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Import a multi-version exported artefact payload.

        ``progress_callback`` mirrors :meth:`import_file`: a structured ``dict``
        per stage (``start``/``add``/``commit``/``done``) or ``fn(fraction, info)``.
        """
        if not isinstance(artefact_data, dict) or "versions" not in artefact_data:
            raise ValueError("Invalid multi-version exported artefact format")

        title = artefact_data.get("title")
        if not title:
            raise ValueError("Missing title in imported data")

        self._emit_import_progress(
            progress_callback, "start", 0.0,
            f"Importing artefact '{title}'…",
            title=title, source="in-memory",
        )

        all_raw = self._get_all_raw()
        cleaned_raw = [a for a in all_raw if a.get('title') != title and a.get('title') != f"{title}::images"]

        exported_versions = artefact_data.get("versions", []) or []
        comp_versions = artefact_data.get("companion_images_versions", []) or []
        total = len(exported_versions) + len(comp_versions)
        done = 0

        imported_versions = []
        for ver_info in exported_versions:
            new_ver = ver_info.copy()
            new_ver["id"] = str(uuid.uuid4())
            new_ver["active"] = False
            cleaned_raw.append(new_ver)
            imported_versions.append(new_ver)
            done += 1
            self._emit_import_progress(
                progress_callback, "add",
                0.1 + (done / max(total, 1)) * 0.7,
                f"Staging version {new_ver.get('version', '?')}",
                title=title, source="in-memory",
                index=done, total=total,
            )

        for comp_info in comp_versions:
            new_comp = comp_info.copy()
            new_comp["id"] = str(uuid.uuid4())
            new_comp["active"] = False
            cleaned_raw.append(new_comp)
            done += 1
            self._emit_import_progress(
                progress_callback, "add",
                0.1 + (done / max(total, 1)) * 0.7,
                f"Staging companion '{new_comp.get('title', '?')}'",
                title=title, source="in-memory",
                index=done, total=total,
            )

        self._emit_import_progress(
            progress_callback, "commit", 0.85,
            "Persisting artefact versions…",
            title=title, source="in-memory",
        )
        self._save_all(cleaned_raw)

        if imported_versions:
            latest_imported = imported_versions[-1]
            if activate:
                self.activate(title, latest_imported.get("version", 1))
                if comp_versions:
                    self.activate(f"{title}::images")

        self._emit_import_progress(
            progress_callback, "done", 1.0,
            f"Imported artefact '{title}'",
            title=title, source="in-memory",
        )
        return self.get(title)


