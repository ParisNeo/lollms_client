# lollms_artefact/_file_import.py
# FileImportMixin — import files of many formats into the artefact system.
#
# IMPORT MODES
# ------------
#   "text"        – Extract plain text only (all text-based formats + PDF).
#                   Result: one text/document artefact, no image artefacts.
#
#   "text_images" – Extract text AND embedded/rendered images.
#                   Images become a *separate*, deactivated image artefact
#                   (title "<filename>::images").  The text artefact embeds
#                   <artefact_image id="<title>::N" /> anchors so the LLM
#                   can correlate pixel data with prose.
#                   Supported: PDF (rendered pages), DOCX (embedded pics),
#                   PPTX (slide thumbnails + embedded pics).
#
#   "images_only" – Rasterise / collect images only, no text extraction.
#                   Each image becomes one page/frame of the image artefact.
#                   Useful for scanned PDFs, pure image files, and slides
#                   where text extraction would be noisy.
#
#   "ocr"         – Render each page to an image, pass it to the LLM vision
#                   API for OCR, stitch the per-page transcripts into a
#                   single text artefact. No image artefact is created.
#                   Requires lollmsClient.llm to support vision input.
#
# IMAGE ARTEFACT CONVENTION
# -------------------------
# Image artefacts created by this module are DEACTIVATED by default.
# They are referenced only through the <artefact_image> anchors in the
# companion text artefact.  The user (or the application UI) can activate
# them if they want the raw pixel data injected into the LLM context.
#
# SUPPORTED FORMATS
# -----------------
# Text-only         : .txt, .md, .csv, .json, .yaml, .yml, .xml, .html,
#                     .htm, .rst, .log, .py, .js, .ts, .java, .c, .cpp,
#                     .cs, .go, .rs, .rb, .php, .swift, .kt, .sh, .bat,
#                     .ps1, .sql, .r, .tex, and any unknown extension
#                     that decodes as UTF-8.
# Rich documents    : .pdf, .docx, .pptx, .xlsx, .odt (text + images)
# Pure images       : .png, .jpg, .jpeg, .bmp, .gif, .webp, .tiff, .tif
#
# DEPENDENCIES (all optional — auto-installed via pipmaster when needed)
# ----------------------------------------------------------------------
#   pipmaster         – Automatic package installer          [pip install pipmaster]
#   pymupdf   (fitz)  – PDF rendering & text extraction      [pip install pymupdf]
#   python-docx       – DOCX parsing                         [pip install python-docx]
#   python-pptx       – PPTX parsing                         [pip install python-pptx]
#   Pillow    (PIL)   – Image I/O & resizing                 [pip install pillow]
#   openpyxl          – XLSX text extraction                 [pip install openpyxl]
#   pdf2image         – PDF rendering fallback               [pip install pdf2image]
#   pypdf             – PDF text extraction fallback         [pip install pypdf]

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os

# Suppress noisy C-level MuPDF stdout/stderr message output
os.environ["PYMUPDF_MESSAGE"] = "fd:2"

import re
import uuid
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, TYPE_CHECKING

from ascii_colors import ASCIIColors

from .lollms_artefact import ArtefactType, make_image_id, ArtefactVisibility
from .data_files import _parse_data_file

if TYPE_CHECKING:
    try:
        from lollms_discussion import LollmsDiscussion
    except ImportError:
        LollmsDiscussion = Any  # type: ignore

# ── pipmaster integration for optional dependencies ─────────────────────────
try:
    import pipmaster as pm
    _PM_AVAILABLE = True
except ImportError:
    _PM_AVAILABLE = False

def _ensure_installed(
    package_name: str,
    import_name: Optional[str] = None,
    package_version: Optional[str] = None,
) -> None:
    """
    Ensure an optional package is installed using pipmaster.
    Falls back to a plain import check if pipmaster is not available.
    """
    if _PM_AVAILABLE:
        if package_version:
            pm.ensure_packages({package_name: package_version})
        else:
            pm.ensure_packages(package_name)
    else:
        # Try a plain import; let the caller handle ImportError
        __import__(import_name or package_name)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMPORT_MODE_TEXT        = "text"
IMPORT_MODE_TEXT_IMAGES = "text_images"
IMPORT_MODE_TEXT_EMBEDDED_IMAGES = "text_embedded_images"
IMPORT_MODE_IMAGES_ONLY = "images_only"
IMPORT_MODE_OCR         = "ocr"
IMPORT_MODE_DATA        = "data"
IMPORT_MODE_DATA_BUNDLE = "data_bundle"
IMPORT_MODE_AUDIO_STT   = "audio_stt"
IMPORT_MODE_AS_IS       = "as_is"

ALL_IMPORT_MODES = {
    IMPORT_MODE_TEXT,
    IMPORT_MODE_TEXT_IMAGES,
    IMPORT_MODE_TEXT_EMBEDDED_IMAGES,
    IMPORT_MODE_IMAGES_ONLY,
    IMPORT_MODE_OCR,
    IMPORT_MODE_DATA,
    IMPORT_MODE_DATA_BUNDLE,
    IMPORT_MODE_AUDIO_STT,
    IMPORT_MODE_AS_IS,
}

# Extensions treated as source code → ArtefactType.CODE
_CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".cc", ".cxx",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".kts", ".sh", ".bash",
    ".zsh", ".fish", ".bat", ".ps1", ".sql", ".r", ".m", ".lua", ".ex", ".exs",
    ".erl", ".hs", ".clj", ".scala", ".dart", ".zig", ".nim", ".v",
}

# Extensions that are "plain text documents"
_TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".json", ".yaml", ".yml", ".xml", ".html", ".htm", ".tex",
    ".ini", ".toml", ".cfg", ".conf", ".properties",
}

# Extensions for rich documents
_RICH_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".odt"}

# Pure image extensions
_IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp",
    ".tiff", ".tif", ".svg",
}

# Max image dimension for LLM context (pixels, longest side)
_MAX_LLM_IMAGE_DIM = 1024
# JPEG quality for rendered page thumbnails
_PAGE_JPEG_QUALITY  = 85
# Max pixels per PDF page when rendering (DPI ~ 150)
_PDF_RENDER_DPI     = 150


# ---------------------------------------------------------------------------
# Small utility helpers
# ---------------------------------------------------------------------------

def _b64_encode(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def _resize_image_bytes(
    img_bytes: bytes,
    max_dim: int = _MAX_LLM_IMAGE_DIM,
    fmt: str = "JPEG",
    quality: int = _PDF_RENDER_DPI,
) -> Tuple[bytes, str]:
    """
    Resize image so its longest side ≤ max_dim.
    Returns (bytes, media_type).
    """
    _ensure_installed("Pillow", "PIL")
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            ratio = max_dim / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format=fmt, quality=_PAGE_JPEG_QUALITY)
        return buf.getvalue(), f"image/{fmt.lower()}"
    except Exception as e:
        ASCIIColors.warning(f"[FileImport] Image resize failed: {e}")
        return img_bytes, "image/jpeg"


def _pil_image_to_b64(img: Any, fmt: str = "JPEG") -> Tuple[str, str]:
    """Convert a PIL image to (base64_str, media_type)."""
    _ensure_installed("Pillow", "PIL")
    buf = io.BytesIO()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.save(buf, format=fmt, quality=_PAGE_JPEG_QUALITY)
    return _b64_encode(buf.getvalue()), f"image/{fmt.lower()}"


_STRUCTURED_DATA_EXTENSIONS = frozenset({
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xml", ".yaml", ".yml",
    ".xlsx", ".xls", ".xlsm", ".parquet", ".feather", ".arrow",
    ".sqlite", ".sqlite3", ".db", ".duckdb", ".pkl", ".pickle",
})


def _is_text_like_extension(ext: str) -> bool:
    """True when the extension denotes human-readable text/code (not structured data)."""
    return ext in _TEXT_EXTENSIONS or ext in _CODE_EXTENSIONS


def _detect_artefact_type_from_mode(path: Path, mode: str) -> str:
    """
    Determines the ArtefactType strictly based on the user's explicit import mode.
    This prevents the .lam Dual-Stream system from hijacking text imports.

    CRITICAL: A file whose extension is human-readable text/code is ALWAYS
    classified as DOCUMENT/CODE — even in ``as_is`` / ``data`` / ``data_bundle``
    modes. Otherwise the .lam dual-stream protocol replaces the real text with a
    data-schema descriptor, and the LLM only ever sees LAM metadata for an object
    that is essentially text.
    """
    ext = path.suffix.lower()

    # Text/code formats are never structured data, regardless of requested mode.
    # This prevents the .lam dual-stream protocol from replacing real text with
    # a data-schema descriptor when a text file is imported in as_is/data mode.
    if _is_text_like_extension(ext):
        return ArtefactType.CODE if ext in _CODE_EXTENSIONS else ArtefactType.DOCUMENT

    if mode in (IMPORT_MODE_AS_IS, IMPORT_MODE_DATA, IMPORT_MODE_DATA_BUNDLE):
        return ArtefactType.FILE
    if mode == IMPORT_MODE_IMAGES_ONLY:
        return ArtefactType.IMAGE
    if mode == IMPORT_MODE_AUDIO_STT:
        return ArtefactType.DOCUMENT

    # If mode is text/text_images/ocr, we force DOCUMENT or CODE
    if ext in _CODE_EXTENSIONS:
        return ArtefactType.CODE
    if ext in _IMAGE_EXTENSIONS:
        return ArtefactType.IMAGE

    return ArtefactType.DOCUMENT


def _parse_yaml_frontmatter(content: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Parses YAML frontmatter enclosed by triple-dashes (---) near the top of a file.
    Enforces strict checks to differentiate skill files from Hugging Face model/dataset README cards,
    while remaining robust to leading BOMs, whitespace, or injected page headers.
    """
    content_stripped = content.strip()

    # Search for frontmatter block anywhere within the first 1000 characters
    m = re.search(r'---(.*?)---', content_stripped[:1000], re.DOTALL)
    if not m:
        return None, content

    yaml_str = m.group(1).strip()
    start_idx = m.start()
    end_idx = m.end()
    body = content_stripped[:start_idx] + content_stripped[end_idx:]

    metadata = {}
    for line in yaml_str.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower()
        v = v.strip().strip("'\"")
        metadata[k] = v

    # Enforce presence of essential skill schema keys (name and category)
    # Hugging Face cards never use category or author as top-level metadata keys.
    if "name" not in metadata or "category" not in metadata:
        return None, content

    return metadata, body.strip()


def _detect_language(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    _MAP = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "jsx", ".tsx": "tsx", ".java": "java",
        ".c": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp",
        ".cs": "csharp", ".go": "go", ".rs": "rust", ".rb": "ruby",
        ".php": "php", ".swift": "swift", ".kt": "kotlin",
        ".sh": "bash", ".bash": "bash", ".zsh": "zsh",
        ".bat": "batch", ".ps1": "powershell", ".sql": "sql",
        ".r": "r", ".lua": "lua", ".html": "html", ".htm": "html",
        ".xml": "xml", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
        ".toml": "toml", ".md": "markdown", ".tex": "latex",
        ".csv": "csv",
    }
    return _MAP.get(ext)


# ---------------------------------------------------------------------------
# Per-format extraction functions
# ---------------------------------------------------------------------------

# ── Plain text / code ──────────────────────────────────────────────────────

def _extract_text_file(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return path.read_bytes().decode("utf-8", errors="replace")


# ── PDF ────────────────────────────────────────────────────────────────────

def _extract_pdf_text(path: Path) -> str:
    """Extract text from all PDF pages as Markdown, preserving tables."""
    try:
        _ensure_installed("pymupdf4llm")
        import pymupdf4llm

        chunks: list[dict] = pymupdf4llm.to_markdown(str(path), page_chunks=True)

        pages = []
        for i, chunk in enumerate(chunks):
            md = (chunk.get("text") or "").strip()
            pages.append(f"## Page {i + 1}\n\n{md}" if md else f"## Page {i + 1}\n\n[No text]")

        return "\n\n".join(pages)

    except Exception as pymupdf4llm_err:
        ASCIIColors.warning(f"[FileImport] pymupdf4llm failed ({pymupdf4llm_err}). Falling back to fitz standard text extraction.")
        try:
            import fitz
            if hasattr(fitz, "TOOLS"):
                try:
                    fitz.TOOLS.mupdf_display_errors(False)
                    fitz.TOOLS.mupdf_display_warnings(False)
                except Exception:
                    pass
            doc = fitz.open(str(path))
            pages = []
            for i, page in enumerate(doc):
                text = (page.get_text("text") or "").strip()
                pages.append(f"## Page {i + 1}\n\n{text}" if text else f"## Page {i + 1}\n\n[No text]")
            doc.close()
            if pages:
                return "\n\n".join(pages)
        except Exception as fitz_err:
            ASCIIColors.warning(f"[FileImport] fitz extraction failed: {fitz_err}. Falling back to pypdf.")

        _ensure_installed("pypdf")
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = []
            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                pages.append(
                    f"## Page {i + 1}\n\n{text}" if text else f"## Page {i + 1}\n\n[No text]"
                )
            return "\n\n".join(pages)
        except Exception as e2:
            raise RuntimeError(f"PDF text extraction failed: {e2}") from e2


def _dataframe_to_markdown(df: Any) -> str:
    """Convert a pandas DataFrame to a Markdown table."""
    try:
        import pandas as pd
        if not isinstance(df, pd.DataFrame):
            return ""
        # Replace newlines in cells with spaces to avoid breaking table format
        clean_df = df.copy()
        for col in clean_df.columns:
            clean_df[col] = clean_df[col].astype(str).str.replace("\n", " ").str.replace("\r", " ")
        return clean_df.to_markdown(index=False)
    except Exception:
        # Minimal fallback if pandas to_markdown fails
        lines = []
        # Header
        headers = [str(c) for c in df.columns]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        return "\n".join(lines)


def _pdf_text_with_embedded_images(path: Path, art_title: str, progress_cb: Optional[Callable[[str], None]] = None) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Extract PDF text as Markdown and extract raw embedded images.
    Returns (text_with_anchors, [(b64, media_type), ...]).
    """
    _ensure_installed("pymupdf", "fitz")
    try:
        import fitz
        if hasattr(fitz, "TOOLS"):
            try:
                fitz.TOOLS.mupdf_display_errors(False)
                fitz.TOOLS.mupdf_display_warnings(False)
            except Exception:
                pass
        doc    = fitz.open(str(path))
        pages_text: List[str] = []
        images: List[Tuple[str, str]] = []

        _has_md = hasattr(fitz.Page, "get_text") and "markdown" in getattr(fitz, "TEXT_FORMATS", set())

        img_count = 0
        for i, page in enumerate(doc):
            if progress_cb:
                try:
                    progress_cb(f"Extracting embedded images from page {i + 1}/{len(doc)}...")
                except Exception:
                    pass
            if _has_md:
                md = page.get_text("markdown").strip()
                text_blk = md if md else "[No selectable text on this page]"
            else:
                text_blk = (page.get_text() or "").strip() or "[No selectable text on this page]"

            # Find and extract raw embedded images on this page
            image_list = page.get_images(full=True)
            page_anchors = []
            for img_info in image_list:
                xref = img_info[0]
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                img_ext = base_image["ext"]
                mt = f"image/{img_ext}"

                # Resize if extremely large to prevent context bloat
                resized, mt2 = _resize_image_bytes(img_bytes, fmt=img_ext.upper())
                images.append((_b64_encode(resized), mt2))

                anchor = f'<artefact_image id="{make_image_id(art_title, img_count)}" />'
                page_anchors.append(anchor)
                img_count += 1

            anchors_text = "\n\n".join(page_anchors) + "\n\n" if page_anchors else ""
            pages_text.append(f"## Page {i + 1}\n\n{anchors_text}{text_blk}")

        doc.close()
        return "\n\n".join(pages_text), images
    except Exception as e:
        ASCIIColors.warning(f"Failed to extract raw embedded images: {e}. Falling back to standard text extraction.")
        return _extract_pdf_text(path), []


def _extract_pdf_pages_as_images(
    path: Path,
    dpi: int = _PDF_RENDER_DPI,
    max_dim: int = _MAX_LLM_IMAGE_DIM,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[Tuple[str, str]]:
    """
    Render each PDF page to a JPEG image.
    Returns list of (base64_str, media_type).
    """
    _ensure_installed("pymupdf4llm", "fitz")
    try:
        import fitz
        if hasattr(fitz, "TOOLS"):
            try:
                fitz.TOOLS.mupdf_display_errors(False)
                fitz.TOOLS.mupdf_display_warnings(False)
            except Exception:
                pass
        doc   = fitz.open(str(path))
        zoom  = dpi / 72.0
        mat   = fitz.Matrix(zoom, zoom)
        pages = []
        for i, page in enumerate(doc):
            if progress_cb:
                try:
                    progress_cb(f"Rendering page {i + 1}/{len(doc)}...")
                except Exception:
                    pass
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_bytes = pix.tobytes("jpeg")
            resized, mt = _resize_image_bytes(img_bytes, max_dim=max_dim, fmt="JPEG")
            pages.append((_b64_encode(resized), mt))
        doc.close()
        return pages
    except ImportError:
        _ensure_installed("pdf2image")
        try:
            from pdf2image import convert_from_path  # type: ignore
            pil_pages = convert_from_path(str(path), dpi=dpi)
            pages = []
            for i, img in enumerate(pil_pages):
                if progress_cb:
                    try:
                        progress_cb(f"Rendering page {i + 1}/{len(pil_pages)}...")
                    except Exception:
                        pass
                b64, mt = _pil_image_to_b64(img)
                img_bytes = base64.b64decode(b64)
                resized, mt2 = _resize_image_bytes(img_bytes, max_dim=max_dim)
                pages.append((_b64_encode(resized), mt2))
            return pages
        except Exception as e2:
            raise RuntimeError(f"PDF page rendering failed: {e2}") from e2


def _pdf_text_with_image_anchors(path: Path, art_title: str, progress_cb: Optional[Callable[[str], None]] = None) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Extract PDF text as Markdown and render pages as images simultaneously.
    Returns (text_with_anchors, [(b64, media_type), ...]).
    """
    _ensure_installed("pymupdf", "fitz")
    try:
        import fitz
        if hasattr(fitz, "TOOLS"):
            try:
                fitz.TOOLS.mupdf_display_errors(False)
                fitz.TOOLS.mupdf_display_warnings(False)
            except Exception:
                pass
        doc    = fitz.open(str(path))
        zoom   = _PDF_RENDER_DPI / 72.0
        mat    = fitz.Matrix(zoom, zoom)
        pages_text: List[str] = []
        images: List[Tuple[str, str]] = []

        _has_md = hasattr(fitz.Page, "get_text") and "markdown" in getattr(fitz, "TEXT_FORMATS", set())

        for i, page in enumerate(doc):
            if progress_cb:
                try:
                    progress_cb(f"Rendering page {i + 1}/{len(doc)}...")
                except Exception:
                    pass
            pix      = page.get_pixmap(matrix=mat, alpha=False)
            img_bytes = pix.tobytes("jpeg")
            resized, mt = _resize_image_bytes(img_bytes)
            images.append((_b64_encode(resized), mt))

            anchor   = f'<artefact_image id="{make_image_id(art_title, i)}" />'

            if _has_md:
                md = page.get_text("markdown").strip()
                text_blk = md if md else "[No selectable text on this page]"
            else:
                # Structured fallback with table detection
                text_blocks = []
                blocks = page.get_text("blocks")
                if blocks:
                    for b in blocks:
                        if len(b) >= 5:
                            txt = str(b[4]).strip()
                            if txt:
                                text_blocks.append(txt)

                tables_md = []
                try:
                    tabs = page.find_tables()
                    for tab in tabs.tables:
                        df = tab.to_pandas()
                        if df is not None and not df.empty:
                            tables_md.append(_dataframe_to_markdown(df))
                except Exception:
                    pass

                if tables_md:
                    combined = "\n\n".join(text_blocks) + "\n\n" + "\n\n".join(tables_md)
                else:
                    combined = "\n\n".join(text_blocks)

                text_blk = combined if combined else "[No selectable text on this page]"

            pages_text.append(f"## Page {i + 1}\n\n{anchor}\n\n{text_blk}")

        doc.close()
        return "\n\n".join(pages_text), images
    except ImportError:
        # Fallback: text only from pypdf, images from pdf2image
        _ensure_installed("pypdf")
        _ensure_installed("pdf2image")
        text   = _extract_pdf_text(path)
        images = _extract_pdf_pages_as_images(path)

        # Re-build text with anchors
        page_blocks = text.split("\n\n## Page ")
        rebuilt: List[str] = []
        for i, block in enumerate(page_blocks):
            anchor = f'<artefact_image id="{make_image_id(art_title, i)}" />'
            if i == 0:
                rebuilt.append(f"{block}\n\n{anchor}")
            else:
                rebuilt.append(f"## Page {block}\n\n{anchor}")
        return "\n\n".join(rebuilt), images


# ── DOCX ───────────────────────────────────────────────────────────────────

def _extract_docx_text(path: Path) -> str:
    _ensure_installed("python-docx", "docx")
    try:
        import docx as _docx
        doc   = _docx.Document(str(path))
        parts = []
        for para in doc.paragraphs:
            if para.style.name.startswith("Heading"):
                level = para.style.name.split()[-1]
                try:
                    hashes = "#" * int(level)
                except ValueError:
                    hashes = "##"
                parts.append(f"{hashes} {para.text}")
            else:
                parts.append(para.text)
        for tbl in doc.tables:
            rows = []
            for row in tbl.rows:
                rows.append(" | ".join(c.text.strip() for c in row.cells))
            parts.append("\n".join(rows))
        return "\n\n".join(p for p in parts if p.strip())
    except Exception as e:
        raise RuntimeError(f"DOCX text extraction failed: {e}") from e


def _extract_docx_embedded_images(path: Path) -> List[Tuple[str, str]]:
    """Extract embedded images from a DOCX file."""
    _ensure_installed("python-docx", "docx")
    try:
        import docx as _docx
        import zipfile
        images: List[Tuple[str, str]] = []
        with zipfile.ZipFile(str(path)) as zf:
            for name in zf.namelist():
                if name.startswith("word/media/") and not name.endswith("/"):
                    raw = zf.read(name)
                    ext = Path(name).suffix.lower()
                    mt  = mimetypes.types_map.get(ext, "image/jpeg")
                    resized, mt2 = _resize_image_bytes(raw, fmt="JPEG")
                    images.append((_b64_encode(resized), mt2))
        return images
    except Exception as e:
        ASCIIColors.warning(f"[FileImport] DOCX image extraction failed: {e}")
        return []


def _docx_text_with_image_anchors(path: Path, art_title: str) -> Tuple[str, List[Tuple[str, str]]]:
    _ensure_installed("python-docx", "docx")
    text   = _extract_docx_text(path)
    images = _extract_docx_embedded_images(path)
    if not images:
        return text, []

    # Append image anchors at the end of the document
    anchors = "\n\n".join(
        f'<artefact_image id="{make_image_id(art_title, i)}" />'
        for i in range(len(images))
    )
    return f"{text}\n\n---\n\n## Embedded Images\n\n{anchors}", images


# ── PPTX ───────────────────────────────────────────────────────────────────

def _extract_pptx_text(path: Path) -> str:
    _ensure_installed("python-pptx", "pptx")
    try:
        from pptx import Presentation
        prs   = Presentation(str(path))
        slides: List[str] = []
        for i, slide in enumerate(prs.slides):
            parts = [f"## Slide {i + 1}"]
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t:
                            parts.append(t)
            slides.append("\n\n".join(parts))
        return "\n\n---\n\n".join(slides)
    except Exception as e:
        raise RuntimeError(f"PPTX text extraction failed: {e}") from e


def _extract_pptx_slide_images(
    path: Path,
    max_dim: int = _MAX_LLM_IMAGE_DIM,
) -> List[Tuple[str, str]]:
    """
    Render PPTX slides as images using python-pptx + Pillow.
    Falls back to extracting embedded image blobs.
    """
    _ensure_installed("python-pptx", "pptx")
    _ensure_installed("Pillow", "PIL")
    images: List[Tuple[str, str]] = []
    try:
        from pptx import Presentation
        from pptx.util import Inches
        prs = Presentation(str(path))

        for slide in prs.slides:
            # Try to collect embedded images from each slide
            for shape in slide.shapes:
                if shape.shape_type == 13:  # MSO_SHAPE_TYPE.PICTURE
                    try:
                        img_bytes = shape.image.blob
                        resized, mt = _resize_image_bytes(img_bytes, max_dim=max_dim)
                        images.append((_b64_encode(resized), mt))
                    except Exception:
                        pass
    except Exception as e:
        ASCIIColors.warning(f"[FileImport] PPTX image extraction: {e}")
    return images


def _pptx_text_with_image_anchors(path: Path, art_title: str) -> Tuple[str, List[Tuple[str, str]]]:
    _ensure_installed("python-pptx", "pptx")
    text   = _extract_pptx_text(path)
    images = _extract_pptx_slide_images(path)
    if not images:
        return text, []

    # Insert image anchors into each slide block
    slide_blocks = re.split(r'\n\n---\n\n', text)
    rebuilt: List[str] = []
    for i, block in enumerate(slide_blocks):
        if i < len(images):
            anchor = f'<artefact_image id="{make_image_id(art_title, i)}" />'
            rebuilt.append(f"{block}\n\n{anchor}")
        else:
            rebuilt.append(block)
    return "\n\n---\n\n".join(rebuilt), images


# ── XLSX ───────────────────────────────────────────────────────────────────

def _extract_xlsx_text(path: Path) -> str:
    _ensure_installed("openpyxl")
    try:
        import openpyxl
        wb    = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        parts = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            parts.append(f"## Sheet: {sheet_name}")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    parts.append(" | ".join(cells))
        wb.close()
        return "\n\n".join(parts)
    except Exception as e:
        raise RuntimeError(f"XLSX text extraction failed: {e}") from e


# ── Pure images ────────────────────────────────────────────────────────────

import difflib

def _normalize_column_name(col_name: str) -> str:
    """
    Normalize a column name for schema comparison.
    - Convert to lowercase
    - Strip whitespace
    - Replace spaces and special chars with underscores
    - Collapse multiple underscores
    """
    import re
    normalized = str(col_name).lower().strip()
    normalized = re.sub(r'[\s\-\.\']+', '_', normalized)  # Replace spaces/dots/hyphens with _
    normalized = re.sub(r'_+', '_', normalized)  # Collapse multiple underscores
    return normalized

def _fuzzy_match_columns(source_cols: List[str], target_cols: List[str], threshold: float = 0.85) -> Dict[str, str]:
    """
    Match source columns to target columns using fuzzy string matching.
    Returns a mapping: {source_col: matched_target_col} for matches above threshold.
    Unmatched source columns are not included in the returned dict.
    """
    if not source_cols or not target_cols:
        return {}

    # Normalize target columns for comparison
    normalized_targets = [_normalize_column_name(c) for c in target_cols]

    mapping = {}
    for src_col in source_cols:
        src_norm = _normalize_column_name(src_col)

        # Find best match using difflib (fuzzy matching)
        matches = difflib.get_close_matches(
            src_norm, normalized_targets, n=1, cutoff=threshold
        )

        if matches:
            matched_target_raw = target_cols[normalized_targets.index(matches[0])]
            mapping[src_col] = matched_target_raw

    return mapping

def _load_image_file(path: Path) -> Tuple[str, str]:
    """Load an image file, resize it, return (base64, media_type)."""
    _ensure_installed("Pillow", "PIL")
    try:
        from PIL import Image
        img = Image.open(str(path))
        if img.mode not in ("RGB", "L", "RGBA"):
            img = img.convert("RGB")
        b64, mt = _pil_image_to_b64(img)
        raw = base64.b64decode(b64)
        resized, mt2 = _resize_image_bytes(raw, max_dim=_MAX_LLM_IMAGE_DIM)
        return _b64_encode(resized), mt2
    except Exception as e:
        raise RuntimeError(f"Image load failed: {e}") from e


# ── OCR via LLM vision ─────────────────────────────────────────────────────

def _ocr_images_with_llm(
    images_b64: List[str],
    lollms_client: Any,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Pass each image to the LLM vision API and ask it to transcribe.
    Returns stitched text.
    """
    pages: List[str] = []
    for i, b64 in enumerate(images_b64):
        if progress_callback:
            progress_callback(f"OCR: transcribing page {i + 1}/{len(images_b64)}…")
        try:
            result = lollms_client.generate_text(
                prompt=(
                    "You are an OCR engine. Transcribe ALL text visible in this image "
                    "exactly as it appears, preserving paragraph breaks. "
                    "Output only the transcribed text — no commentary, no markdown "
                    "code fences, no preamble."
                ),
                images=[b64],
                n_predict=4096,
                temperature=0.0,
            )
            pages.append(f"## Page {i + 1}\n\n{result.strip()}")
        except Exception as e:
            ASCIIColors.warning(f"[FileImport] OCR page {i + 1} failed: {e}")
            pages.append(f"## Page {i + 1}\n\n[OCR failed: {e}]")
    return "\n\n".join(pages)


# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------


class FileImportMixin:
    """
    Adds import_file() to LollmsDiscussion.

    Usage
    -----
    result = discussion.import_file(
        path        = "/path/to/document.pdf",
        mode        = "text_images",   # "text" | "text_images" | "images_only" | "ocr"
        title       = None,            # auto-derived from filename if None
        activate    = True,            # activate text artefact immediately
        progress_cb = my_callback,     # optional fn(str) for status updates
    )

    Returns
    -------
    {
        "text_artefact":   dict | None,   # created/updated text artefact
        "image_artefact":  dict | None,   # created image artefact (deactivated)
        "mode":            str,
        "page_count":      int,
        "image_count":     int,
        "warnings":        [str],
    }
    """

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
        """Import a file, forwarding optional audio-transcription options.

        Non-audio files ignore the transcription kwargs entirely. Audio/media
        files can be transcribed by passing ``transcribe_audio=True`` (default)
        plus the output-shaping options documented on
        :meth:`ArtefactManager.import_file`.

        In addition to the dedicated ``stt_*`` / ``timestamp`` / ``diarize``
        named arguments, this facade accepts an arbitrary ``transcribe_kwargs``
        dict (or ``**extra_transcribe_kwargs`` keyword spread) of engine-specific
        generation parameters, forwarded verbatim to the STT engine. The full
        list of Whisper parameters accepted via ``transcribe_kwargs`` — including
        ``beam_size``, ``temperature``, ``word_timestamps``, ``initial_prompt``,
        ``condition_on_previous_text``, ``compression_ratio_threshold``,
        ``logprob_threshold``, ``no_speech_threshold``, ``patience``,
        ``length_penalty``, ``suppress_tokens``, ``task``, ``fp16``, ``device``,
        ``without_timestamps``, ``prompt``, ``clip_timestamps``,
        ``hallucination_silence_threshold``, ``prepend_punctuations`` and
        ``append_punctuations`` — is documented on
        :meth:`ArtefactManager.import_file`.

        Args:
            transcribe_kwargs: Optional dict of engine-specific STT parameters
                (merged with ``**extra_transcribe_kwargs``). Framework-owned
                keys (``model``/``progress_callback``/``timestamp``/
                ``time_granularity``/``language``/``participants``) are ignored
                with a warning so the import stays deterministic.
            **extra_transcribe_kwargs: Additional engine-specific STT parameters
                merged into ``transcribe_kwargs`` (e.g.
                ``import_file("a.mp3", beam_size=5, word_timestamps=True)``).
        """
        if not file_path:
            raise ValueError("file_path is required.")
        if not str(file_path).startswith(("http://", "https://")):
            p = Path(file_path)
            if not p.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
        merged_kwargs: Dict[str, Any] = dict(transcribe_kwargs or {})
        # ``**extra_transcribe_kwargs`` wins over conflicting ``transcribe_kwargs``
        # keys so an explicit keyword call-site override is always honored.
        merged_kwargs.update(extra_transcribe_kwargs)
        return self.artefact_manager.import_file(
            file_path=file_path,
            title=title,
            active=active,
            parse_data_schema=parse_data_schema,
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
            transcribe_kwargs=merged_kwargs,
        )

    def import_file(
        self,
        path: Union[str, Path],
        mode: str = IMPORT_MODE_TEXT,
        title: Optional[str] = None,
        activate: bool = True,
        progress_cb: Optional[Callable[[str], None]] = None,
        description: Optional[str] = None,
        on_conflict: str = "suffix",
    ) -> Dict[str, Any]:
        """
        Import a file into the artefact system.

        Parameters
        ----------
        path        : Path to the file on disk.
        mode        : One of "text", "text_images", "images_only", "ocr", "data", "data_bundle".
        title       : Artefact title (defaults to full filename with extension).
        activate    : Whether to activate the text artefact immediately.
        progress_cb : Optional callable receiving progress strings.
        description : Optional description text appended to the artifact content.
        on_conflict : Strategy if an artifact with the same title exists.
                      "suffix" (default): Renames the new file (e.g., file_1.md).
                      "version": Creates a new version of the existing artifact.
                      "overwrite": Replaces content without incrementing version.
                      "replace": Completely purges all previous versions and creates a new v1.

        Returns
        -------
        Dict with keys: text_artefact, image_artefact, mode,
                        page_count, image_count, warnings.
        """
        path     = Path(path)
        warnings: List[str] = []

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if mode not in ALL_IMPORT_MODES:
            raise ValueError(
                f"Unknown import mode '{mode}'. "
                f"Choose from: {sorted(ALL_IMPORT_MODES)}"
            )

        ext   = path.suffix.lower()
        title = title or path.name

        def _progress(msg: str):
            ASCIIColors.info(f"[FileImport] {msg}")
            if progress_cb:
                try:
                    progress_cb(msg)
                except Exception:
                    pass

        _progress(f"Importing '{path.name}' in mode='{mode}'")

        # ── BINARY TEXT DOCUMENT .MD SUFFIX DOTOCOL ──
        # CRITICAL FIX: For rich text formats (.pdf, .docx, .pptx, .xlsx) imported in 
        # text-extraction modes, we MUST append `.md` to the title.
        # If we keep the original `.pdf` extension, the `_sync_tool_artifacts` logic 
        # misclassifies it as a binary data file, overwrites the extracted text with 
        # a "Data File" metadata placeholder, and corrupts the version history (v2 bump).
        _RICH_TEXT_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".odt"}
        if ext in _RICH_TEXT_EXTS and mode in (IMPORT_MODE_TEXT, IMPORT_MODE_TEXT_IMAGES, IMPORT_MODE_TEXT_EMBEDDED_IMAGES, IMPORT_MODE_OCR):
            # Only append .md if it doesn't already end with .md
            if not title.lower().endswith(".md"):
                title = f"{title}.md"
            _progress(f"Appended .md suffix to title for rich text import: '{title}'")

        text_artefact:  Optional[Dict] = None
        image_artefact: Optional[Dict] = None
        page_count  = 0
        image_count = 0

        # ── Determine file category ──────────────────────────────────────────
        is_plain_text = ext in _TEXT_EXTENSIONS or ext in _CODE_EXTENSIONS
        is_pdf        = ext == ".pdf"
        is_docx       = ext == ".docx"
        is_pptx       = ext == ".pptx"
        is_xlsx       = ext == ".xlsx"
        is_image_file = ext in _IMAGE_EXTENSIONS
        is_audio_file = ext in (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac")

        # ── data_bundle mode (Folder Ingestion) ──────────────────────────────
        if mode == IMPORT_MODE_DATA_BUNDLE:
            if not path.is_dir():
                warnings.append(f"data_bundle mode requires a directory path, got: {path}")
                mode = IMPORT_MODE_TEXT
            else:
                _progress(f"Scanning folder for data files: {path}")
                # Data-bundle universe:
                #   - CSV/XLSX files → schema-fusion pipeline (existing behavior)
                #   - Native SQLite DBs → preserved as-is (no fusion, no rename)
                # The two populations are kept strictly separate so a native DB
                # never gets duplicated as "{name}_consolidated.db / {name}.db / {name}".
                tabular_exts = {".csv", ".tsv", ".xlsx", ".xls"}
                sqlite_exts  = {".db", ".sqlite", ".sqlite3"}
                csv_xlsx_files: List[Path] = []
                sqlite_files: List[Path] = []

                def _has_sqlite_magic(p: Path) -> bool:
                    """Sniff SQLite header (16-byte magic). Extension-independent."""
                    try:
                        with open(p, "rb") as _fh:
                            return _fh.read(16) == b"SQLite format 3\x00"
                    except Exception:
                        return False

                # 1. SCAN PHASE: classify every relevant file (ignoring compilation dirs)
                from .lollms_artefact import _is_ignored_path
                for root, dirs, filenames in os.walk(path):
                    dirs[:] = [d for d in dirs if not _is_ignored_path(d)]
                    for fname in filenames:
                        f_path = Path(root) / fname
                        if _is_ignored_path(f_path):
                            continue
                        ext_l = f_path.suffix.lower()
                        if ext_l in sqlite_exts:
                            # Extension says SQLite — verify the magic to reject
                            # text files that merely carry a .db suffix.
                            if _has_sqlite_magic(f_path):
                                sqlite_files.append(f_path)
                            else:
                                # Misnamed: treat as plain tabular candidate
                                csv_xlsx_files.append(f_path)
                                warnings.append(
                                    f"File '{f_path.name}' has a SQLite extension but no SQLite header; "
                                    f"treating as tabular data."
                                )
                        elif ext_l in tabular_exts:
                            csv_xlsx_files.append(f_path)
                        else:
                            # Header-based detection for extensionless SQLite files
                            try:
                                if f_path.is_file() and f_path.stat().st_size >= 16 and _has_sqlite_magic(f_path):
                                    sqlite_files.append(f_path)
                            except Exception:
                                pass

                if not csv_xlsx_files and not sqlite_files:
                    warnings.append("No supported SQLite/CSV/XLSX data files found in the folder.")
                    mode = IMPORT_MODE_TEXT

                # ── 1a. NATIVE SQLITE FILES: preserve 1:1 (no fusion, no rename) ──
                # Compute the destination workspace root once (shared by both paths).
                from .lollms_artefact import _is_ignored_path as _ign
                _disc = self if hasattr(self, 'workspace_path') else getattr(self, '_discussion', None)
                _ws_path = getattr(_disc, 'workspace_path', None) if _disc is not None else None
                workspace_dir = Path(_ws_path) if _ws_path else Path("./data_workspace")
                if not _ws_path:
                    try:
                        from lollms_client.app.Discussion_UI.server import APP_WORKSPACE_DIR as awd  # type: ignore
                        if awd is not None:
                            workspace_dir = awd
                    except ImportError:
                        pass
                workspace_dir.mkdir(exist_ok=True)

                preserved_sqlite_artefacts: List[Dict[str, Any]] = []
                for sqlite_src in sqlite_files:
                    try:
                        # Preserve relative subfolder structure under the bundle root
                        try:
                            rel_path = sqlite_src.relative_to(path)
                        except ValueError:
                            rel_path = Path(sqlite_src.name)
                        dest_path = workspace_dir / rel_path
                        dest_path.parent.mkdir(parents=True, exist_ok=True)

                        _progress(f"Preserving native SQLite file: {rel_path}")
                        raw_bytes = sqlite_src.read_bytes()
                        dest_path.write_bytes(raw_bytes)

                        # Build the .lam schema descriptor (no sidecar twins).
                        lam_schema, _, _ = _parse_data_file(
                            dest_path,
                            dest_path.name,
                            version=1,
                            progress_cb=progress_cb,
                            skip_sidecar_write=True,
                        )

                        # Write the .lam companion file next to the .db so data-scouting
                        # tools can find the schema on disk without a dedicated artefact
                        # type. The .lam itself is registered as a FILE artefact.
                        lam_disk_path = dest_path.with_suffix(dest_path.suffix + ".lam")
                        try:
                            lam_disk_path.write_text(lam_schema, encoding="utf-8")
                        except Exception as lam_write_err:
                            warnings.append(
                                f"Failed to write .lam companion for '{rel_path}': {lam_write_err}"
                            )

                        art_title = str(rel_path).replace("\\", "/")
                        existing = self.artefacts.get(art_title)
                        if existing is None:
                            art = self.artefacts.add(
                                title=art_title,
                                artefact_type=ArtefactType.FILE,
                                content=lam_schema,
                                active=activate,
                                file_ext=dest_path.suffix.lower(),
                                version=1,
                                read_only=True,
                                physical_data=raw_bytes,
                                logical_content=lam_schema,
                                commit_message=f"Preserved native SQLite '{rel_path}' from bundle import",
                            )
                        else:
                            art = self.artefacts.update(
                                title=art_title,
                                new_content=lam_schema,
                                new_type=ArtefactType.FILE,
                                active=activate,
                                bump_version=True,
                                logical_content=lam_schema,
                                physical_data=raw_bytes,
                            )

                        # Register the .lam companion file as a FILE artefact too
                        lam_title = f"{art_title}.lam"
                        existing_lam = self.artefacts.get(lam_title)
                        if existing_lam is None:
                            self.artefacts.add(
                                title=lam_title,
                                artefact_type=ArtefactType.FILE,
                                content=lam_schema,
                                active=False,
                                file_ext=".lam",
                                version=1,
                                read_only=True,
                                visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                                commit_message=f"Schema descriptor for '{rel_path}'",
                            )
                        else:
                            self.artefacts.update(
                                title=lam_title,
                                new_content=lam_schema,
                                new_type=ArtefactType.FILE,
                                bump_version=True,
                                visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                            )

                        preserved_sqlite_artefacts.append(art)
                    except Exception as sqlite_err:
                        warnings.append(f"Failed to preserve SQLite '{sqlite_src.name}': {sqlite_err}")

                if preserved_sqlite_artefacts:
                    _progress(
                        f"Preserved {len(preserved_sqlite_artefacts)} native SQLite datasource(s)."
                    )

                # If no tabular files remain, we are done — return the preserved SQLite artefacts.
                if not csv_xlsx_files:
                    primary = preserved_sqlite_artefacts[0] if preserved_sqlite_artefacts else None
                    return {
                        "text_artefact": primary,
                        "image_artefact": None,
                        "mode": IMPORT_MODE_DATA_BUNDLE,
                        "page_count": 0,
                        "image_count": 0,
                        "preserved_sqlite": preserved_sqlite_artefacts,
                        "warnings": warnings,
                    }

                if True:  # keep block structure for the tabular-fusion path
                    _progress(f"Found {len(csv_xlsx_files)} data files. Analyzing schemas...")
                    _ensure_installed("pandas")
                    _ensure_installed("openpyxl")
                    import pandas as pd
                    import sqlite3
                    from collections import defaultdict

                    # `workspace_dir` was already resolved above during the SQLite
                    # preservation pass; reuse it to guarantee both paths write to
                    # the same destination root.
                    workspace_dir = workspace_dir

                    # Schema fingerprinting with normalized column names for better grouping
                    schema_groups = defaultdict(list)
                    schema_info_map = {}  # signature -> (normalized_columns, raw_columns_sample)

                    for f_idx, f_path in enumerate(csv_xlsx_files):
                        _progress(f"Analyzing schema [{f_idx+1}/{len(csv_xlsx_files)}]: {f_path.name}")
                        try:
                            ext = f_path.suffix.lower()
                            if ext in (".csv", ".tsv"):
                                sep = "\t" if ext == ".tsv" else ("," if ";" not in f_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0] else ";")
                                df = pd.read_csv(str(f_path), nrows=1)  # Read header only
                            elif ext in (".xlsx", ".xls"):
                                xl = pd.ExcelFile(str(f_path))
                                if len(xl.sheet_names) == 1:
                                    df = pd.read_excel(str(f_path), sheet_name=xl.sheet_names[0], nrows=1)
                                else:
                                    df = pd.read_excel(str(f_path), sheet_name=xl.sheet_names[0], nrows=1)
                            else:
                                continue

                            normalized_signature = tuple(sorted(
                                _normalize_column_name(str(c)) 
                                for c in df.columns
                            ))

                            schema_groups[normalized_signature].append(f_path)
                            # Store info once per group (using first file as representative)
                            if normalized_signature not in schema_info_map:
                                schema_info_map[normalized_signature] = list(df.columns)  # Keep raw names for reference

                        except Exception as e:
                            warnings.append(f"Skipped {f_path.name} during schema analysis: {e}")

                    _progress(f"Found {len(schema_groups)} unique data structures. Fusing duplicates...")

                    db_path = workspace_dir / f"{title}_consolidated.db"
                    conn = sqlite3.connect(str(db_path))

                    tables_created = 0
                    total_rows_ingested = 0
                    table_details = []

                    for idx, (sig, file_list) in enumerate(schema_groups.items()):
                        _progress(f"Fusing schema group {idx+1}/{len(schema_groups)} ({len(file_list)} files)...")
                        try:
                            # Read ALL files in this group and concatenate them WITH source tracking
                            dfs_to_concat = []
                            sample_rows_info = []  # Store first few rows + filenames for LLM naming

                            # First pass: read all files to establish master column set with fuzzy matching
                            file_data_list = []
                            reference_columns = None

                            for f_path in file_list:
                                ext = f_path.suffix.lower()
                                _progress(f"  Reading: {f_path.name}")

                                if ext in (".csv", ".tsv"):
                                    sep = "\t" if ext == ".tsv" else ("," if ";" not in f_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0] else ";")
                                    df = pd.read_csv(str(f_path), sep=sep)
                                elif ext in (".xlsx", ".xls"):
                                    xl = pd.ExcelFile(str(f_path))
                                    sheet_name = xl.sheet_names[0]
                                    df = pd.read_excel(str(f_path), sheet_name=sheet_name)

                                file_data_list.append((f_path, df))

                            # Establish reference columns from first file
                            if file_data_list:
                                reference_columns = list(file_data_list[0][1].columns)

                                # Second pass: align all files to reference schema using fuzzy matching
                                for f_path, df in file_data_list:
                                    _progress(f"  Aligning columns: {f_path.name}")

                                    # Fuzzy match current file's columns to reference columns
                                    column_mapping = _fuzzy_match_columns(df.columns.tolist(), reference_columns)

                                    # Create a new dataframe with aligned columns
                                    aligned_df = df.copy()

                                    # Rename matched columns to reference names
                                    for src_col, target_col in column_mapping.items():
                                        if src_col != target_col:  # Only rename if different
                                            aligned_df.rename(columns={src_col: target_col}, inplace=True)

                                    # Add missing columns from reference that don't exist in this file
                                    existing_cols = set(aligned_df.columns)
                                    for ref_col in reference_columns:
                                        if ref_col not in existing_cols:
                                            aligned_df[ref_col] = None  # Fill missing with NaN

                                    # Remove extra columns not in reference (they shouldn't be there if grouped correctly, but safety check)
                                    aligned_df = aligned_df[[c for c in reference_columns if c in aligned_df.columns]]

                                    # Add source_file column AFTER alignment
                                    aligned_df['source_file'] = f_path.name
                                    dfs_to_concat.append(aligned_df)

                                    # Collect sample data for LLM naming (first 3 rows as representative samples)
                                    if len(sample_rows_info) < 5:
                                        sample_rows_info.append({
                                            "filename": f_path.name,
                                            "sample": aligned_df.head(3).to_dict('records')
                                        })

                            # Fuse into one massive dataframe per schema group
                            if dfs_to_concat:
                                _progress(f"  Concatenating {len(dfs_to_concat)} DataFrames for group {idx+1}...")
                                fused_df = pd.concat(dfs_to_concat, ignore_index=True)

                                # Clean column names to ensure SQL compatibility (replace spaces/special chars with underscore)
                                fused_df.columns = [str(c).replace(" ", "_").replace("-", "_").replace(".", "_") for c in fused_df.columns]

                                # Generate meaningful table name using LLM
                                _ensure_installed("pipmaster")
                                import pipmaster as pm

                                # Prepare context for LLM naming
                                columns_info = "\n".join([f"  • {col}" for col in fused_df.columns])
                                sample_preview = f"\nSample data from {len(sample_rows_info)} source file(s):\n"
                                for sample_info in sample_rows_info[:3]:
                                    sample_preview += f"\n--- From: {sample_info['filename']} ---\n"
                                    for row_idx, row_data in enumerate(sample_info['sample'][:2]):
                                        preview = ", ".join([f"{k}: {v}" for k, v in list(row_data.items())[:5]])
                                        sample_preview += f"  Row {row_idx+1}: {preview}...\n"

                                naming_prompt = (
                                    "You are a data architect. Based on the following database schema and sample data, "
                                    "propose a meaningful table name that describes what this data represents.\n\n"
                                    "COLUMNS:\n" + columns_info + "\n\n" + sample_preview + "\n\n"
                                    "Return ONLY the table name (no explanations, no quotes). "
                                    "Use snake_case format. Keep it under 50 characters."
                                )

                                try:
                                    # Use LLM to generate table name if available
                                    llm_available = False
                                    llm_table_name = None

                                    if hasattr(self, 'lollmsClient') and self.lollmsClient:
                                        try:
                                            _progress(f"  Generating table name via LLM...")
                                            response = self.lollmsClient.generate_text(
                                                prompt=naming_prompt,
                                                n_predict=50,
                                                temperature=0.3
                                            )
                                            llm_table_name = response.strip().lower()[:50]
                                            if llm_table_name and not any(c in llm_table_name for c in '!"#$%&()*+,:;<=>?@[]^`{|}'):
                                                llm_available = True
                                        except Exception:
                                            pass

                                    # Use LLM name or fallback to generated name
                                    if llm_available and llm_table_name:
                                        table_name = f"data_{llm_table_name}"
                                    else:
                                        # Fallback: use first 3 words from first filename + columns signature
                                        base_name = '_'.join(file_list[0].stem.split('_')[:2])
                                        key_cols = fused_df.columns[:3] if len(fused_df.columns) >= 3 else fused_df.columns
                                        table_name = f"data_{base_name}_{'_'.join(key_cols)}"

                                    # Ensure valid SQL identifier
                                    table_name = re.sub(r'[^a-zA-Z0-9_]', '_', table_name.lower())
                                    if len(table_name) > 60: 
                                        table_name = table_name[:58] + "_"

                                except Exception as naming_err:
                                    # Fallback on error
                                    base_name = '_'.join(file_list[0].stem.split('_')[:2])
                                    key_cols = fused_df.columns[:3] if len(fused_df.columns) >= 3 else fused_df.columns
                                    table_name = f"data_{base_name}_{'_'.join(key_cols)}"

                                # Save to DB - sanitize table name for SQLite compatibility
                                safe_table_name = re.sub(r'[^a-zA-Z0-9_]', '_', table_name)
                                if len(safe_table_name) > 63: 
                                    safe_table_name = safe_table_name[:61] + "_"

                                _progress(f"  Writing table '{safe_table_name}' to SQLite ({len(fused_df):,} rows)...")
                                fused_df.to_sql(safe_table_name, conn, if_exists='append', index=False)

                                # Commit immediately to ensure data is persisted
                                conn.commit()

                                tables_created += 1
                                total_rows_ingested += len(fused_df)
                                table_details.append({
                                    'safe_name': safe_table_name,
                                    'display_name': table_name,
                                    'files_merged': len(file_list),
                                    'rows': len(fused_df)
                                })

                        except Exception as e:
                            warnings.append(f"Failed to fuse group {idx}: {e}")

                    conn.close()

                    # Build schema summary AFTER all tables are created with actual counts
                    schema_summary = [f"# Data Bundle: {title}\n"]
                    schema_summary.append(f"Format: Consolidated SQLite Database (Schema Fused)\n")
                    schema_summary.append(f"Source Folder: {path}\n")
                    schema_summary.append(f"Total Files Scanned: {len(csv_xlsx_files)}\n")
                    schema_summary.append(f"Unique Structures Found: {len(schema_groups)}\n\n")

                    if table_details:
                        for td in table_details:
                            schema_summary.append(
                                f"  • Table '{td['safe_name']}' (display: {td['display_name']}) "
                                f"({td['files_merged']} files merged | {td['rows']:,} rows)"
                            )

                    schema_summary.append(f"\nTotal Tables Created: {tables_created}")
                    schema_summary.append(f"Total Rows Ingested: {total_rows_ingested:,}")

                    # Append description if provided
                    if description and description.strip():
                        schema_summary.append("\n---\n")
                        schema_summary.append("## Description\n")
                        schema_summary.append(description.strip())

                    text = "\n".join(schema_summary)

                    _progress(f"Reading consolidated database bytes from disk...")
                    db_physical_bytes = None
                    try:
                        db_physical_bytes = db_path.read_bytes()
                    except Exception as read_err:
                        ASCIIColors.error(f"Failed to read consolidated database bytes: {read_err}")

                    # Build a proper SQLite schema description for the .lam logical twin
                    # so the LLM knows the exact table names, column names, and types.
                    sqlite_schema_lines = [f"# SQLite Database: {title}.db"]
                    try:
                        schema_conn = sqlite3.connect(str(db_path))
                        schema_cursor = schema_conn.cursor()
                        schema_cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                        db_tables = [row[0] for row in schema_cursor.fetchall() if row[0] != "sqlite_sequence"]
                        for t_name in db_tables:
                            schema_cursor.execute(f'PRAGMA table_info("{t_name}")')
                            cols_info = schema_cursor.fetchall()
                            col_names = [c[1] for c in cols_info]
                            col_types = [c[2] or "TEXT" for c in cols_info]
                            schema_cursor.execute(f'SELECT COUNT(*) FROM "{t_name}"')
                            row_count = schema_cursor.fetchone()[0]

                            schema_line = f"## Table: {t_name} ({row_count:,} rows)\nColumns: "
                            schema_line += ", ".join([f"{cn} ({ct})" for cn, ct in zip(col_names, col_types)])
                            sqlite_schema_lines.append(schema_line)
                        schema_conn.close()
                    except Exception as schema_err:
                        ASCIIColors.warning(f"Failed to extract SQLite schema for .lam: {schema_err}")

                    lam_content = "\n".join(sqlite_schema_lines)
                    # Append the human-readable summary as well
                    lam_content += f"\n\n---\n{text}"

                    # Create the artifact
                    # Store description in metadata for future reference
                    extra_meta = {}
                    if description and description.strip():
                        extra_meta["description"] = description.strip()

                    # Write the .lam companion file next to the consolidated .db
                    # so data-scouting tools discover the schema on disk.
                    db_title_with_ext = f"{title}.db"
                    try:
                        lam_disk_path = workspace_dir / f"{db_title_with_ext}.lam"
                        lam_disk_path.write_text(lam_content, encoding="utf-8")
                    except Exception as lam_write_err:
                        warnings.append(f"Failed to write .lam companion for consolidated DB: {lam_write_err}")

                    _progress(f"Registering consolidated database artifact (as-is FILE)...")
                    art = self.artefacts.add(
                        title=db_title_with_ext,
                        artefact_type=ArtefactType.FILE,
                        content=lam_content,
                        active=activate,
                        file_ext=".db",
                        version=1,
                        read_only=True,
                        physical_data=db_physical_bytes,
                        logical_content=lam_content,
                        **extra_meta
                    )
                    # Also register the .lam companion as a FILE artefact
                    lam_title = f"{db_title_with_ext}.lam"
                    if self.artefacts.get(lam_title) is None:
                        self.artefacts.add(
                            title=lam_title,
                            artefact_type=ArtefactType.FILE,
                            content=lam_content,
                            active=False,
                            file_ext=".lam",
                            version=1,
                            read_only=True,
                            visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                            commit_message=f"Schema descriptor for '{db_title_with_ext}'",
                        )
                    _progress(f"Data bundle consolidation complete. Reduced {len(csv_xlsx_files)} files to {tables_created} tables.")
                    return {
                        "text_artefact": art,
                        "image_artefact": None,
                        "mode": mode,
                        "page_count": 0,
                        "image_count": 0,
                        "preserved_sqlite": preserved_sqlite_artefacts,
                        "warnings": warnings,
                    }

        # ── as_is mode (Native Binary/Document Preservation) ─────────────────
        # CRITICAL: Text files must never be imported "as-is" as a FILE artefact —
        # that would surface LAM metadata instead of the actual text. Fall through
        # to the normal text-extraction path below so the LLM sees the content.
        if mode == IMPORT_MODE_AS_IS and _is_text_like_extension(ext):
            _progress(
                f"'{path.name}' is a text file — importing as text content "
                f"instead of a binary FILE artefact."
            )
            mode = IMPORT_MODE_TEXT
        if mode == IMPORT_MODE_AS_IS:
            _progress(f"Importing '{path.name}' as-is (native file preservation)...")
            clean_title = title
            if not clean_title.lower().endswith(ext) and ext:
                clean_title = f"{clean_title}{ext}"

            try:
                raw_physical_bytes = path.read_bytes()
                file_size = len(raw_physical_bytes)
            except Exception as e:
                raw_physical_bytes = b""
                file_size = 0
                warnings.append(f"Could not read raw bytes for '{path.name}': {e}")

            descriptor_lines = [
                f"# As-Is File: {clean_title}\n",
                f"- **Filename**: `{clean_title}`",
                f"- **Format**: {ext.upper().lstrip('.') if ext else 'Binary/Raw'}",
                f"- **Size**: {file_size:,} bytes",
                f"- **Location**: `./{clean_title}`",
                f"- **Mode**: AS-IS (Native file preserved in workspace without markdown conversion)",
                f"\n> **Note**: This file is kept in its native format and is NOT injected into prompt context as markdown.",
                f"> Use the document tools (`tool_inspect_document`, `tool_read_document_content`, `tool_grep_document`, `tool_modify_docx`, `tool_modify_excel`, `tool_modify_pptx_slide`, `tool_modify_pdf_annotation`) to inspect, search, or edit it selectively without context bloat."
            ]

            if description and description.strip():
                descriptor_lines.append(f"\n## Description\n{description.strip()}")

            descriptor_content = "\n".join(descriptor_lines)

            # Ensure raw file is written directly into workspace_data/
            try:
                if getattr(self, "workspace_data_path", None):
                    ws_dir = Path(self.workspace_data_path)
                else:
                    base_ws = Path(self.workspace_path) if getattr(self, "workspace_path", None) else Path("./data_workspace")
                    disc_id = getattr(self, "id", "default")
                    ws_dir = base_ws / disc_id / "workspace_data"

                ws_dir.mkdir(parents=True, exist_ok=True)
                target_file_path = ws_dir / clean_title
                target_file_path.write_bytes(raw_physical_bytes)
            except Exception as w_err:
                warnings.append(f"Failed to write physical file to workspace: {w_err}")

            art = self.artefacts.add(
                title=clean_title,
                artefact_type=ArtefactType.FILE,
                content=descriptor_content,
                active=activate,
                file_ext=ext,
                version=1,
                read_only=False,
                physical_data=raw_physical_bytes,
                logical_content=descriptor_content,
                visibility=ArtefactVisibility.FULL if activate else ArtefactVisibility.TREE_UNLOCKABLE,
                commit_message=f"Imported '{path.name}' as-is"
            )

            _progress(f"As-Is file imported successfully: '{clean_title}'")
            return {
                "text_artefact": art,
                "image_artefact": None,
                "mode": mode,
                "page_count": 0,
                "image_count": 0,
                "warnings": warnings,
            }

        # ── data mode (Single File) ──────────────────────────────────────────
        # Data files are as-is FILE artefacts. The schema lives in a sibling
        # '.lam' file so tools and LLM discovery both work without a dedicated
        # DATA artefact type.
        # CRITICAL: A plain text/code file is NOT structured data — importing it
        # via the data pipeline would surface a LAM schema instead of the actual
        # text. Delegate such files to the text-extraction path below.
        # A text/code file is NOT structured data. Importing it through the data
        # pipeline would surface a LAM schema instead of the actual text content,
        # so delegate such files to the text-extraction path below.
        _structured_data_exts = {
            ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xml",
            ".yaml", ".yml", ".xlsx", ".xls", ".xlsm", ".parquet",
            ".feather", ".arrow", ".sqlite", ".sqlite3", ".db",
            ".duckdb", ".pkl", ".pickle",
        }
        if mode == IMPORT_MODE_DATA and _is_text_like_extension(ext) and ext not in _structured_data_exts:
            _progress(
                f"'{path.name}' is a text file, not structured data — "
                f"importing as text content."
            )
            mode = IMPORT_MODE_TEXT
        if mode == IMPORT_MODE_DATA:
            _progress("Analyzing structured data file...")

            clean_title = title
            double_ext = ext + ext
            if clean_title.lower().endswith(double_ext):
                clean_title = clean_title[:-len(ext)]
                _progress(f"Normalized title '{title}' -> '{clean_title}' to remove double extension.")
            if not clean_title.lower().endswith(ext):
                clean_title = f"{clean_title}{ext}"

            _progress(f"Final artifact title (with extension): '{clean_title}'")

            # Build the schema (never side-write copies; source file is the artefact)
            parse_result = _parse_data_file(
                path, clean_title, version=1, progress_cb=progress_cb, skip_sidecar_write=True,
            )
            if len(parse_result) == 3:
                schema_text, _, raw_physical_bytes = parse_result
            else:
                schema_text, _ = parse_result
                raw_physical_bytes = None
            if raw_physical_bytes is None:
                try:
                    raw_physical_bytes = path.read_bytes()
                except Exception as e:
                    _progress(f"Warning: Could not read raw bytes: {e}")

            full_description = schema_text
            if description and description.strip():
                full_description = f"## Description\n{description.strip()}\n\n{schema_text}"

            # Write the .lam companion alongside the source (workspace root)
            lam_disk_path = path.with_suffix(path.suffix + ".lam")
            try:
                lam_disk_path.write_text(full_description, encoding="utf-8")
            except Exception as lam_write_err:
                warnings.append(f"Failed to write .lam companion: {lam_write_err}")

            atype = ArtefactType.FILE

            existing = self.artefacts.get(clean_title)
            if existing is None:
                art = self.artefacts.add(
                    title=clean_title,
                    artefact_type=atype,
                    content=full_description,
                    active=activate,
                    file_ext=ext,
                    version=1,
                    read_only=True,
                    physical_data=raw_physical_bytes,
                    logical_content=full_description,
                    commit_message="Imported via FileImport engine (mode=data)"
                )
            else:
                art = self.artefacts.update(
                    title=clean_title,
                    new_content=full_description,
                    new_type=atype,
                    active=activate,
                    file_ext=ext,
                    version=1,
                    read_only=True,
                    physical_data=raw_physical_bytes,
                    logical_content=full_description,
                )

            # Register the .lam companion artefact
            lam_title = f"{clean_title}.lam"
            if self.artefacts.get(lam_title) is None:
                self.artefacts.add(
                    title=lam_title,
                    artefact_type=ArtefactType.FILE,
                    content=full_description,
                    active=False,
                    file_ext=".lam",
                    version=1,
                    read_only=True,
                    visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                    commit_message=f"Schema descriptor for '{clean_title}'",
                )

            _progress("Data analysis complete.")
            return {
                "text_artefact": art,
                "image_artefact": None,
                "mode": mode,
                "page_count": 0,
                "image_count": 0,
                "warnings": warnings,
            }

        # ── images_only: pure image files ────────────────────────────────────
        if mode == IMPORT_MODE_IMAGES_ONLY:
            images_data: List[Tuple[str, str]] = []

            if is_image_file:
                _progress("Loading image file…")
                b64, mt = _load_image_file(path)
                images_data = [(b64, mt)]
                page_count  = 1

            elif is_pdf:
                _progress("Rendering PDF pages…")
                images_data = _extract_pdf_pages_as_images(path, progress_cb=progress_cb)
                page_count  = len(images_data)

            elif is_pptx:
                _progress("Extracting PPTX slide images…")
                images_data = _extract_pptx_slide_images(path)
                page_count  = len(images_data)

            elif is_docx:
                _progress("Extracting DOCX embedded images…")
                images_data = _extract_docx_embedded_images(path)
                page_count  = len(images_data)

            else:
                warnings.append(f"images_only mode: no image extraction for '{ext}' files.")

            if images_data:
                image_count = len(images_data)
                imgs_b64  = [x[0] for x in images_data]
                imgs_mt   = [x[1] for x in images_data]
                image_artefact = self.artefacts.add(
                    title             = f"{title}::images",
                    artefact_type     = ArtefactType.IMAGE,
                    content           = f"Images extracted from '{path.name}' ({image_count} page(s)).",
                    images            = imgs_b64,
                    image_media_types = imgs_mt,
                    active            = activate,   # Respect active parameter!
                )
                _progress(f"Image artefact created: '{title}::images' ({image_count} image(s), active={activate})")

                # Generate anchors text
                anchors_content = f"# {title} (Images Only)\n\n" + "\n\n".join(
                    f"## Page {i + 1}\n\n<artefact_image id=\"{make_image_id(f'{title}::images', i)}\" />"
                    for i in range(image_count)
                )
                text_artefact = self._import_save_text(title, anchors_content, path, mode, activate)
                _progress(f"Companion text/anchors artefact created: '{title}' (active={activate})")

            return {
                "text_artefact":  text_artefact,
                "image_artefact": image_artefact,
                "mode":           mode,
                "page_count":     page_count,
                "image_count":    image_count,
                "warnings":       warnings,
            }

        # ── ocr mode ────────────────────────────────────────────────────────
        if mode == IMPORT_MODE_OCR:
            lc = getattr(self, "lollmsClient", None)
            if lc is None:
                raise RuntimeError("OCR mode requires lollmsClient to be set on the discussion.")

            images_data = []

            if is_image_file:
                _progress("Loading image for OCR…")
                b64, mt = _load_image_file(path)
                images_data = [(b64, mt)]

            elif is_pdf:
                _progress("Rendering PDF pages for OCR…")
                images_data = _extract_pdf_pages_as_images(path)

            elif is_pptx:
                _progress("Extracting PPTX images for OCR…")
                images_data = _extract_pptx_slide_images(path)
                if not images_data:
                    warnings.append("No slide images found in PPTX; falling back to text extraction.")
                    text = _extract_pptx_text(path)
                    text_artefact = self._import_save_text(title, text, path, mode, activate)
                    return {
                        "text_artefact": text_artefact, "image_artefact": None,
                        "mode": mode, "page_count": 0, "image_count": 0, "warnings": warnings,
                    }

            elif is_docx:
                _progress("Extracting DOCX images for OCR…")
                images_data = _extract_docx_embedded_images(path)
                if not images_data:
                    warnings.append("No embedded images in DOCX; falling back to text extraction.")
                    text = _extract_docx_text(path)
                    text_artefact = self._import_save_text(title, text, path, mode, activate)
                    return {
                        "text_artefact": text_artefact, "image_artefact": None,
                        "mode": mode, "page_count": 0, "image_count": 0, "warnings": warnings,
                    }

            else:
                warnings.append(f"OCR mode not applicable for '{ext}'; using text extraction.")
                text = _extract_text_file(path)
                text_artefact = self._import_save_text(title, text, path, mode, activate)
                return {
                    "text_artefact": text_artefact, "image_artefact": None,
                    "mode": mode, "page_count": 0, "image_count": 0, "warnings": warnings,
                }

            page_count  = len(images_data)
            images_b64  = [x[0] for x in images_data]
            ocr_text    = _ocr_images_with_llm(images_b64, lc, _progress)
            _progress(f"OCR complete — {page_count} page(s) transcribed")

            text_artefact = self._import_save_text(title, ocr_text, path, mode, activate)

            return {
                "text_artefact":  text_artefact,
                "image_artefact": None,
                "mode":           mode,
                "page_count":     page_count,
                "image_count":    0,
                "warnings":       warnings,
            }

        # ── text and text_images modes ───────────────────────────────────────
        include_images = (mode in (IMPORT_MODE_TEXT_IMAGES, IMPORT_MODE_TEXT_EMBEDDED_IMAGES))
        extract_embedded = (mode == IMPORT_MODE_TEXT_EMBEDDED_IMAGES)
        text:   str                    = ""
        images_data: List[Tuple[str, str]] = []

        # Force activate to be True so text files are automatically fully loaded
        activate = True

        if is_plain_text:
            _progress("Reading text file…")
            text = _extract_text_file(path)
            # No image extraction for plain text

        elif is_audio_file or mode == IMPORT_MODE_AUDIO_STT:
            _progress("Transcribing audio file via STT...")
            lc = getattr(self, "lollmsClient", None)
            if lc is None or not getattr(lc, "stt", None):
                raise RuntimeError("Audio file import requires a Speech-to-Text (STT) model to be configured and active in your settings.")
            source_title = title
            if not title.lower().endswith(".md"):
                title = f"{title}.md"
                _progress(f"Appended .md suffix to title for audio transcript import: '{title}'")
            try:
                raw_transcript = lc.transcribe_audio(path)
                text = f"# Audio Transcript: {source_title}\n*File source: {path.name}*\n\n{raw_transcript}"
                _progress("Audio transcription complete!")
            except Exception as e:
                raise RuntimeError(f"Audio transcription failed: {e}")

        elif is_pdf:
            if extract_embedded:
                _progress("Extracting PDF text + raw embedded images…")
                text, images_data = _pdf_text_with_embedded_images(path, title, progress_cb=progress_cb)
            elif include_images:
                _progress("Extracting PDF text + rendering pages…")
                text, images_data = _pdf_text_with_image_anchors(path, title, progress_cb=progress_cb)
            else:
                _progress("Extracting PDF text…")
                text = _extract_pdf_text(path)
            page_count = text.count("\n## Page ")

        elif is_docx:
            if include_images:
                _progress("Extracting DOCX text + embedded images…")
                text, images_data = _docx_text_with_image_anchors(path, title)
            else:
                _progress("Extracting DOCX text…")
                text = _extract_docx_text(path)

        elif is_pptx:
            if include_images:
                _progress("Extracting PPTX text + slide images…")
                text, images_data = _pptx_text_with_image_anchors(path, title)
            else:
                _progress("Extracting PPTX text…")
                text = _extract_pptx_text(path)

        elif is_xlsx:
            _progress("Extracting XLSX content…")
            text = _extract_xlsx_text(path)
            if include_images:
                warnings.append("XLSX files have no embedded images to extract.")

        elif is_image_file:
            # Single image: make it a text artefact with one anchor + image
            if include_images:
                _progress("Loading image…")
                b64, mt = _load_image_file(path)
                images_data = [(b64, mt)]
                anchor = f'<artefact_image id="{make_image_id(title, 0)}" />'
                text   = f"# {title}\n\n{anchor}\n"
            else:
                _progress("Image file in text mode — storing metadata only.")
                text = f"# {title}\n\n[Image file: {path.name}]"

        else:
            # Unknown extension — attempt UTF-8 text read
            try:
                _progress(f"Unknown extension '{ext}' — attempting text read…")
                text = _extract_text_file(path)
                warnings.append(f"Extension '{ext}' not natively supported; treated as plain text.")
            except Exception as e:
                raise RuntimeError(
                    f"Cannot import '{path.name}': unsupported format and binary read failed. {e}"
                )

        # ── Save text artefact ───────────────────────────────────────────────
        text_artefact = self._import_save_text(title, text, path, mode, activate, on_conflict=on_conflict)

        # ── Save image artefact (deactivated) ────────────────────────────────
        if include_images and images_data:
            image_count = len(images_data)
            imgs_b64    = [x[0] for x in images_data]
            imgs_mt     = [x[1] for x in images_data]
            image_artefact = self.artefacts.add(
                title             = f"{title}::images",
                artefact_type     = ArtefactType.IMAGE,
                content           = (
                    f"Images extracted from '{path.name}' ({image_count} image(s)).\n"
                    f"Referenced from artefact '{title}' via <artefact_image> anchors."
                ),
                images            = imgs_b64,
                image_media_types = imgs_mt,
                active            = False,   # deactivated — injected via anchors only
            )
            _progress(
                f"Image artefact '{title}::images' created "
                f"({image_count} image(s), deactivated)"
            )

        _progress("Import complete.")
        return {
            "text_artefact":  text_artefact,
            "image_artefact": image_artefact,
            "mode":           mode,
            "page_count":     page_count or (len(images_data) if images_data else 0),
            "image_count":    image_count,
            "warnings":       warnings,
        }

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _import_save_text(
        self,
        title:    str,
        text:     str,
        path:     Path,
        mode:     str,
        activate: bool,
        on_conflict: str = "suffix",
    ) -> Dict:
        """
        Create or update the text artefact for the imported content.
        
        Args:
            on_conflict: Strategy when an artifact with the same title exists.
                         "suffix" (default): Renames the new file (e.g., file_1.md).
                         "version": Creates a new version of the existing artifact.
                         "overwrite": Replaces content without incrementing version.
                         "replace": Completely purges all previous versions and creates a new v1.
        """
        # If the title already has an extension (e.g., we appended .md), we don't add the source suffix.
        if "." not in title and path.suffix:
            title = f"{title}{path.suffix.lower()}"

        # Parse YAML frontmatter dynamically to detect skills
        metadata, body = _parse_yaml_frontmatter(text)

        if metadata:
            title = metadata.get("name", title)
            atype = ArtefactType.SKILL
            text = body
            extra_data = {
                "description": metadata.get("description", ""),
                "category": metadata.get("category", "lollms_client/general"),
                "author": metadata.get("author", "Unknown"),
                "skill_version": metadata.get("version", "1.0.0"),
                "created_at": metadata.get("created", datetime.utcnow().isoformat())
            }
        else:
            atype = _detect_artefact_type_from_mode(path, mode)
            extra_data = {}
            # 🛑 CRITICAL FIX: We DO NOT inject file_ext for text imports.
            # Injecting file_ext triggers the .lam dual-stream protocol in ArtefactManager,
            # which replaces the extracted text with a binary data schema.
            # Only `data`/`data_bundle` modes should inject file_ext (via FILE).
            if atype == ArtefactType.FILE:
                extra_data["file_ext"] = path.suffix.lower()
            elif title.lower().endswith(".md"):
                # 🛑 FORCE .md FILE EXTENSION FOR RICH TEXT IMPORTS
                # This guarantees the physical twin is written as `file.pdf.md` on disk,
                # completely bypassing the binary data file protocols in _sync_tool_artifacts.
                extra_data["file_ext"] = ".md"

        language = _detect_language(path)

        existing = self.artefacts.get(title)

        # Explicitly force visibility to FULL when import is set to activate,
        # ensuring the LLM instantly sees the document content.
        visibility_value = ArtefactVisibility.FULL if activate else ArtefactVisibility.HIDDEN

        if existing is None:
            art = self.artefacts.add(
                title         = title,
                artefact_type = atype,
                content       = text,
                language      = language,
                active        = activate,
                visibility    = visibility_value,
                **extra_data
            )
            ASCIIColors.success(f"[FileImport] Created artefact '{title}' of type '{atype}'")
            return art

        # ── CONFLICT RESOLUTION ──
        if on_conflict == "suffix":
            # CRITICAL FIX: Base the new title on the EXISTING artifact's title,
            # not the source file's stem. This ensures importing 'README_from_elsewhere.md'
            # into 'README.md' creates 'README_1.md', not 'README_from_elsewhere_1.md'.
            existing_title = existing.get("title", title)
            p = Path(existing_title)
            base_stem = p.stem
            ext = p.suffix.lower() or path.suffix.lower()
            
            counter = 1
            new_title = f"{base_stem}_{counter}{ext}"
            
            # Ensure we don't clash with sanitized titles if they differ
            while self.artefacts.get(new_title) is not None:
                counter += 1
                new_title = f"{base_stem}_{counter}{ext}"
            
            art = self.artefacts.add(
                title         = new_title,
                artefact_type = atype,
                content       = text,
                language      = language,
                active        = activate,
                visibility    = visibility_value,
                **extra_data
            )
            ASCIIColors.success(f"[FileImport] Conflict resolved via suffix. Created artefact '{new_title}'")
            
        elif on_conflict == "version":
            art = self.artefacts.update(
                title       = title,
                new_content = text,
                new_type    = atype,
                language    = language,
                active      = activate,
                visibility  = visibility_value,
                bump_version= True,
                **extra_data
            )
            ASCIIColors.success(f"[FileImport] Conflict resolved via versioning. Updated '{title}' → v{art.get('version', '?')}")
            
        elif on_conflict == "overwrite":
            art = self.artefacts.update(
                title       = title,
                new_content = text,
                new_type    = atype,
                language    = language,
                active      = activate,
                visibility  = visibility_value,
                bump_version= False,
                **extra_data
            )
            ASCIIColors.success(f"[FileImport] Conflict resolved via overwrite. Replaced content in '{title}'")

        elif on_conflict == "replace":
            # 1. Purge all existing versions and physical files
            self.artefacts.remove(title)
            
            # 2. Create a completely new v1 baseline
            art = self.artefacts.add(
                title         = title,
                artefact_type = atype,
                content       = text,
                language      = language,
                active        = activate,
                visibility    = visibility_value,
                version       = 1,
                **extra_data
            )
            ASCIIColors.success(f"[FileImport] Conflict resolved via replace. Purged history and created new v1 for '{title}'")

        else:
            raise ValueError(f"Unknown on_conflict strategy: '{on_conflict}'. Must be 'suffix', 'version', 'overwrite', or 'replace'.")

        return art
