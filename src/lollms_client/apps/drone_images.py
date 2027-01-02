
"""Clipboard / file image staging shared by every CLI drone.

A CLI drone lets the user attach an image to the *next* prompt — the way a
desktop chat client does. Each drone's REPL calls into this module:

    from lollms_client.apps.drone_images import AttachedImages, try_handle_paste

    attached = AttachedImages()
    ...                                        # in the input loop:
    if try_handle_paste(line, attached):       # /paste, /paste <path>, /paste-clear
        continue
    ...
    result = persona.chat(prompt=line, images=attached.paths() or None, ...)
    attached.clear()                           # single-shot

`grab_clipboard_image()` (from `lollms_shell.clipboard_image`) does the
platform work (Windows: PowerShell `Get-Clipboard`, plus Explorer file copies;
macOS/Linux best-effort). This module only owns the *staging* UX so all drones
behave identically.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

#: Images pasted from the clipboard land in the user's home cache
#: (``~/.lollms/.lollms_shell_clipboard``), i.e. OUTSIDE the agent workspace.
#: Every read of such a path is refused by the python sandbox's scoped-access
#: gate — so a paste must be *copied* into a workspace-local attachment folder
#: before it is staged for the next prompt.
SANDBOX_ATTACH_REL = Path(".lollms_code") / "attachments"


def _safe_name(raw: str) -> str:
    """Sanitize a file stem so it cannot escape the attachment folder."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw or "image").strip("._-") or "image"
    return stem[:80]


class AttachedImages:
    """Images staged for the **next** prompt only.

    Deliberately single-shot: after a turn is sent the list is cleared, so a
    screenshot pasted for one question is never silently re-sent on every later
    one (that would burn vision tokens and confuse the model).

    Every image is *copied* into ``<workspace>/.lollms_code/attachments/`` at
    staging time so the agent's tools (python sandbox, shell, VLM) can read the
    pixels without tripping the workspace scoped-access gate.
    """

    def __init__(self, stage_dir: Optional[Path] = None) -> None:
        self._paths: List[Path] = []
        self._stage_dir: Optional[Path] = Path(stage_dir) if stage_dir else None

    @property
    def stage_dir(self) -> Path:
        """Workspace-local folder holding the staged copies (created on demand)."""
        if self._stage_dir is None:
            self._stage_dir = Path.cwd() / SANDBOX_ATTACH_REL
        try:
            self._stage_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return self._stage_dir

    def set_stage_dir(self, stage_dir: Optional[Path]) -> None:
        """Redirect staging (e.g. when the agent's workspace differs from CWD)."""
        self._stage_dir = Path(stage_dir) if stage_dir else None

    def __bool__(self) -> bool:
        return bool(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def paths(self) -> List[Path]:
        return list(self._paths)

    def _localize(self, source: Path) -> Path:
        """Copy ``source`` into the stage dir; return the sandbox-local path.

        Falls back to ``source`` unchanged when the copy fails (read-only FS,
        same file, no permissions) — staging an unreadable path is worse than
        staging the pristine one and letting the caller report the problem.
        """
        try:
            resolved = source.resolve()
        except OSError:
            resolved = source
        try:
            stage_root = self.stage_dir.resolve()
            resolved.relative_to(stage_root)
            return resolved  # already inside the sandbox
        except (OSError, ValueError):
            pass
        try:
            dest_root = self.stage_dir
            dest = dest_root / f"{_safe_name(resolved.stem)}_{uuid.uuid4().hex[:6]}{resolved.suffix.lower()}"
            shutil.copy2(str(resolved), str(dest))
            return dest.resolve() if dest.exists() else dest
        except OSError:
            return resolved

    def add(self, path: Path) -> bool:
        """Stage ``path``; return False when it is already staged."""
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in self._paths:
            return False
        local = self._localize(resolved)
        if local in self._paths:
            return False
        self._paths.append(local)
        return True

    def clear(self) -> None:
        self._paths.clear()

    def describe(self) -> str:
        """Short badge for the prompt line, e.g. ``[1 image] ``."""
        if not self._paths:
            return ""
        noun = "image" if len(self._paths) == 1 else "images"
        return f"[{len(self._paths)} {noun}] "


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def _say(kind: str, text: str) -> None:
    """Print one coloured status line (ascii_colors when available)."""
    try:
        from ascii_colors import ASCIIColors
        fn = {
            "ok": ASCIIColors.green,
            "warn": ASCIIColors.yellow,
            "err": ASCIIColors.red,
            "info": ASCIIColors.info,
        }.get(kind)
        if fn is not None:
            fn(text)
            return
    except Exception:
        pass
    print(text)


def _human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def _grab(grabber=None):
    """Return the clipboard result, or None when the platform helper is absent."""
    if grabber is None:
        try:
            from lollms_client.apps.lollms_shell.clipboard_image import (
                grab_clipboard_image as grabber,
            )
        except Exception:
            return None
    try:
        return grabber()
    except Exception:
        return None


def stage_clipboard_image(attached: AttachedImages, grabber=None) -> bool:
    """Grab the clipboard image and stage it. Prints the outcome."""
    result = _grab(grabber)
    if result is None:
        _say("warn", "  • Clipboard image support is unavailable on this platform.")
        return False
    if result:
        added = attached.add(result.image_path)
        name = result.image_path.name
        size_note = ""
        try:
            size_note = f" ({_human_bytes(result.image_path.stat().st_size)})"
        except OSError:
            pass
        if added:
            _say(
                "ok",
                f"  ✓ {result.source} attached: {name}{size_note} "
                f"— it will be sent with your next message ({len(attached)} staged).",
            )
        else:
            _say("info", f"  • {name} is already staged.")
        return True
    if getattr(result, "is_empty", False):
        _say(
            "warn",
            "  • The clipboard holds no image.\n"
            "    Take a screenshot first:  Win+Shift+S  (Snipping Tool) or  PrtScn,\n"
            "    or copy an image file in Explorer, then run /paste again.",
        )
        return False
    _say("err", f"  ✗ Could not read the clipboard: {getattr(result, 'error', '?')}")
    return False


def stage_image_file(attached: AttachedImages, raw_path: str) -> bool:
    """Stage an explicit image file path."""
    candidate = Path(raw_path).expanduser()
    try:
        if not candidate.is_file():
            _say("err", f"  ✗ No such file: {candidate}")
            return False
    except OSError as exc:
        _say("err", f"  ✗ Cannot access {candidate}: {exc}")
        return False
    suffix = candidate.suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        _say(
            "err",
            f"  ✗ '{suffix or candidate.name}' is not a supported image "
            f"(png, jpg, jpeg, webp, gif, bmp, tif).",
        )
        return False
    if attached.add(candidate):
        _say(
            "ok",
            f"  ✓ Attached {candidate.name} "
            f"— it will be sent with your next message ({len(attached)} staged).",
        )
    else:
        _say("info", f"  • {candidate.name} is already staged.")
    return True


#: Commands recognised by `try_handle_paste` (compared lower-cased, stripped).
PASTE_COMMANDS = ("/paste", "/paste-image", "/paste-clear", "/unpaste")


def try_handle_paste(line: str, attached: AttachedImages, grabber=None) -> bool:
    """Handle a `/paste` command line: True when the line was consumed.

    Recognises `/paste` (clipboard), `/paste <path>` (file) and
    `/paste-clear` / `/unpaste`.
    """
    text = (line or "").strip()
    low = text.lower()
    if low in ("/paste", "/paste-image"):
        stage_clipboard_image(attached, grabber)
        return True
    if low.startswith("/paste "):
        stage_image_file(attached, text[len("/paste "):].strip())
        return True
    if low in ("/paste-clear", "/unpaste"):
        if attached:
            count = len(attached)
            attached.clear()
            _say("info", f"  ✓ Cleared {count} staged image(s).")
        else:
            _say("info", "  • No images staged.")
        return True
    return False


def drop_warning_if_any(had_images: bool, result: dict) -> None:
    """Print the 'image was NOT sent — model has no vision' warning when due."""
    if not had_images:
        return
    try:
        dropped = bool(result.get("images_dropped"))
    except Exception:
        dropped = False
    if dropped:
        _say(
            "warn",
            "  ⚠️  Your image was NOT sent: the active model reports no vision "
            "capability.\n"
            "     Switch to a vision model (llava, qwen-vl, gpt-4o, …) to use screenshots.",
        )


def model_supports_vision(client) -> bool:
    """Best-effort probe: can the active binding consume image blocks?"""
    try:
        if hasattr(client, "has_vision_capability"):
            if bool(client.has_vision_capability()):
                return True
        if hasattr(client, "llm") and getattr(client.llm, "supports_vision", False):
            return bool(client.llm.supports_vision)
        if getattr(client, "supports_vision", False):
            return bool(client.supports_vision)
    except Exception:
        return False
    return False


def paste_help_lines(indent: str = "  ") -> List[str]:
    """The `/paste` block for a drone's `/help` text (ascii_colors markup)."""
    return [
        f"{indent}[cyan]/paste[/cyan]            — attach the image currently on the clipboard",
        f"{indent}[cyan]/paste <path>[/cyan]     — attach an image file",
        f"{indent}[cyan]/paste-clear[/cyan]      — drop staged images",
    ]


__all__ = [
    "AttachedImages",
    "IMAGE_SUFFIXES",
    "PASTE_COMMANDS",
    "stage_clipboard_image",
    "stage_image_file",
    "try_handle_paste",
    "drop_warning_if_any",
    "model_supports_vision",
    "paste_help_lines",
]
