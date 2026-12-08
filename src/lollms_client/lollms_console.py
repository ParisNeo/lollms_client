
"""Verbosity-aware console helpers for lollms_client internals.

Library-level diagnostics (handbag loading, LCP mounting, personality debug,
config resolution) used to be written straight to the console via
``ASCIIColors``. That made every embedding host — a GUI, a web server, a CLI
app like ``lollms_shell`` — print internal chatter the user never asked for,
with no way to turn it off.

This module gives those call sites a single, honest contract:

* **Silent by default.** Nothing is printed unless the operator opts in.
* **Two opt-in switches.**
  - Environment: ``LOLLMS_VERBOSE=1`` (or ``LOLLMS_DEBUG=1``) enables it.
  - API: ``set_verbose(True)`` / ``logging.getLogger("lollms").setLevel(...)``.
* **Never swallows real errors.** ``error`` and ``critical`` always print.
* **Zero hard dependency.** Falls back to plain ``print`` if ``ascii_colors``
  is unavailable, so importing this module can never fail.

Call sites should prefer these helpers over raw ``ASCIIColors`` calls::

    from lollms_client.lollms_console import vinfo, vwarn, vsuccess, verror

    vinfo("[Handbag] Auto-discovered 2 .db datastore(s)")   # silent unless verbose
    verror("[Handbag] RAG initialisation failed: %s", exc)  # always shown
"""

from __future__ import annotations

import os
import sys

__all__ = [
    "is_verbose",
    "set_verbose",
    "vinfo",
    "vdebug",
    "vwarn",
    "vsuccess",
    "verror",
]

_ENV_TRUTHY = frozenset({"1", "true", "yes", "on", "y", "t"})

# Read once at import time; ``set_verbose`` mutates it afterwards so hosts that
# configure verbosity programmatically are respected too.
_VERBOSE: bool = any(
    os.environ.get(name, "").strip().lower() in _ENV_TRUTHY
    for name in ("LOLLMS_VERBOSE", "LOLLMS_DEBUG")
)


def is_verbose() -> bool:
    """True when library diagnostics should reach the console."""
    return _VERBOSE


def set_verbose(enabled: bool) -> None:
    """Programmatically enable/disable library diagnostics."""
    global _VERBOSE
    _VERBOSE = bool(enabled)


def _emit(level: str, message: str, args: tuple) -> None:
    """Format safely and write through ASCIIColors when possible."""
    try:
        text = message % args if args else message
    except (TypeError, ValueError):
        # A malformed ``%s`` in a diagnostic must never crash the caller.
        text = f"{message} {args!r}" if args else str(message)

    writer = getattr(_ascii_colors(), level, None) if level != "success" else getattr(
        _ascii_colors(), "success", None
    )
    if callable(writer):
        try:
            writer(text)
            return
        except Exception:
            pass
    try:
        print(text, file=sys.stderr)
    except Exception:
        pass


def _ascii_colors():
    """Lazily resolve ``ASCIIColors``; ``None``-like object on failure."""
    try:
        from ascii_colors import ASCIIColors  # noqa: WPS433 (intentional lazy import)

        return ASCIIColors
    except Exception:
        return _NullColors()


class _NullColors:
    """Fallback used when ``ascii_colors`` is not installed."""

    @staticmethod
    def info(text):
        print(text, file=sys.stderr)

    @staticmethod
    def warning(text):
        print(text, file=sys.stderr)

    @staticmethod
    def success(text):
        print(text, file=sys.stderr)

    @staticmethod
    def error(text):
        print(text, file=sys.stderr)


def vinfo(message: str, *args) -> None:
    """Informational diagnostic — printed only in verbose mode."""
    if _VERBOSE:
        _emit("info", message, args)


def vdebug(message: str, *args) -> None:
    """Fine-grained debug diagnostic — printed only in verbose mode."""
    if _VERBOSE:
        _emit("info", message, args)


def vwarn(message: str, *args) -> None:
    """Warning diagnostic — printed only in verbose mode."""
    if _VERBOSE:
        _emit("warning", message, args)


def vsuccess(message: str, *args) -> None:
    """Success diagnostic — printed only in verbose mode."""
    if _VERBOSE:
        _emit("success", message, args)


def verror(message: str, *args) -> None:
    """Real error — ALWAYS printed, regardless of verbosity."""
    _emit("error", message, args)
