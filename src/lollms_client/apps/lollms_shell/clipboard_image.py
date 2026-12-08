
"""Clipboard image capture for lollms_shell.

Grabs an image from the system clipboard so the user can *paste* a screenshot
into the shell agent instead of describing it.

Windows is the primary target (CTRL+A / PrtScn / Snipping Tool all land in the
clipboard as CF_DIB). Two strategies are tried in order:

  1. ``PIL.ImageGrab.grabclipboard()`` — returns an ``Image``, a list of file
     paths (when Explorer copied *files*), or ``None``.
  2. A Windows-only ``win32clipboard`` CF_DIB read, which covers clipboard
     payloads PIL declines to decode.

Both are optional dependencies: the module degrades to "clipboard unavailable"
rather than raising, because a missing screenshot never justifies crashing an
interactive session.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

#: Clipboard image file paths are kept under the user's cache, not the CWD, so
#: the shell agent's workspace stays clean.
_CACHE_DIR_NAME = ".lollms_shell_clipboard"

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


class ClipboardResult:
    """Outcome of a clipboard probe.

    Attributes:
        image_path: Path to a written PNG/JPG on success, else None.
        source: Human-readable description ("clipboard image", "clipboard file").
        error: Reason the clipboard could not be read, or None on success.
        is_empty: True when the clipboard was readable but held no image.
    """

    __slots__ = ("image_path", "source", "error", "is_empty")

    def __init__(
        self,
        image_path: Optional[Path] = None,
        source: str = "",
        error: Optional[str] = None,
        is_empty: bool = False,
    ):
        self.image_path = image_path
        self.source = source
        self.error = error
        self.is_empty = is_empty

    def __bool__(self) -> bool:
        return self.image_path is not None


def _cache_dir() -> Path:
    """Returns (and creates) the clipboard scratch directory."""
    root = Path.home() / ".lollms" / _CACHE_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def _existing_image_from_files(paths: list) -> Optional[Path]:
    """Returns the first existing image path from a clipboard file list."""
    for raw in paths:
        try:
            candidate = Path(raw)
        except (TypeError, ValueError):
            continue
        try:
            if candidate.is_file() and candidate.suffix.lower() in _IMAGE_SUFFIXES:
                return candidate
        except OSError:
            continue
    return None


def _save_pil_image(image) -> Path:
    """Persists a PIL image as PNG in the cache dir and returns its path."""
    dest = _cache_dir() / f"pasted_{uuid.uuid4().hex[:8]}.png"
    # PNG keeps lossless pixels for UI/text screenshots, which is what we need.
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA")
    image.save(dest, format="PNG")
    return dest


def _grab_with_pillow() -> ClipboardResult:
    """Strategy 1: PIL.ImageGrab (cross-platform best effort)."""
    try:
        from PIL import ImageGrab
    except ImportError:
        return ClipboardResult(error="Pillow is not installed")

    try:
        grabbed = ImageGrab.grabclipboard()
    except Exception as exc:  # OSError on headless/locked sessions
        return ClipboardResult(error=f"clipboard read failed: {exc}")

    if grabbed is None:
        return ClipboardResult(is_empty=True)

    # Explorer "Copy" on files yields a list of paths rather than pixels.
    if isinstance(grabbed, list):
        found = _existing_image_from_files(grabbed)
        if found is not None:
            return ClipboardResult(image_path=found, source="clipboard file")
        return ClipboardResult(is_empty=True)

    try:
        return ClipboardResult(
            image_path=_save_pil_image(grabbed), source="clipboard image"
        )
    except Exception as exc:
        return ClipboardResult(error=f"could not save clipboard image: {exc}")


def _grab_with_win32() -> ClipboardResult:
    """Strategy 2: Windows CF_DIB read via pywin32."""
    try:
        import win32clipboard  # type: ignore
        import win32con  # type: ignore
        from PIL import Image
    except ImportError:
        return ClipboardResult(error="pywin32 and Pillow are required")

    try:
        win32clipboard.OpenClipboard()
    except Exception as exc:
        return ClipboardResult(error=f"clipboard unavailable: {exc}")
    try:
        if not win32clipboard.IsClipboardFormatAvailable(win32con.CF_DIB):
            return ClipboardResult(is_empty=True)
        dib = win32clipboard.GetClipboardData(win32con.CF_DIB)
    except Exception as exc:
        return ClipboardResult(error=f"clipboard read failed: {exc}")
    finally:
        try:
            win32clipboard.CloseClipboard()
        except Exception:
            pass

    try:
        import io

        # CF_DIB carries a BITMAPINFOHEADER with no file header; PIL wants a BMP,
        # so we synthesise the 14-byte BITMAPFILEHEADER in front of it.
        header = b"BM" + (len(dib) + 14).to_bytes(4, "little") + b"\x00\x00\x00\x00"
        header += (14 + 40).to_bytes(4, "little")
        image = Image.open(io.BytesIO(header + dib))
        return ClipboardResult(
            image_path=_save_pil_image(image), source="clipboard image"
        )
    except Exception as exc:
        return ClipboardResult(error=f"could not decode clipboard bitmap: {exc}")


def grab_clipboard_image() -> ClipboardResult:
    """Reads an image (or image file) from the clipboard.

    Returns a ClipboardResult whose `image_path` is set on success. Never raises.
    """
    first = _grab_with_pillow()
    if first:
        return first
    # PIL reports "empty" when the payload is a DIB it declined to decode, so a
    # win32 attempt is still worthwhile; genuine errors are retried too, since
    # the two APIs fail for different reasons.
    second = _grab_with_win32()
    if second:
        return second
    if first.is_empty and second.is_empty:
        return ClipboardResult(is_empty=True)
    return ClipboardResult(error=second.error or first.error)
