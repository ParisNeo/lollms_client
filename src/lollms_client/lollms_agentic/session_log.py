
"""File logger for multi-agent sessions.

Writes every prompt / system prompt / round / tool / reply line to
``<workspace>/.lollms/logs/multi_agent_YYYYmmdd_HHMMSS.log`` so an operator can
verify exactly what each agent (orchestrator + workers) received.

Disabled by default; enable with ``ma_log_to_file`` in the multi-agent config
(CLI: /config → Multi-Agent Collaboration → Log all to file).
"""
from __future__ import annotations

import datetime
import threading
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()
_LOGGER: Optional["SessionLogger"] = None


class SessionLogger:
    """Thread-safe append-only text log for one multi-agent session."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path: Optional[Path] = Path(path) if path else None
        self._fh: Optional[Any] = None
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "a", encoding="utf-8")
            except Exception:
                self._fh = None

    @property
    def enabled(self) -> bool:
        return self._fh is not None

    def log(self, tag: str, text: Any = "") -> None:
        """Append one entry: ``[HH:MM:SS] [tag] text``."""
        if self._fh is None:
            return
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        body = "" if text is None else str(text)
        entry = f"[{stamp}] [{tag}] {body}\n"
        with _LOCK:
            try:
                self._fh.write(entry)
                self._fh.flush()
            except Exception:
                pass

    def block(self, tag: str, title: str, text: Any = "") -> None:
        """Append a delimited block (great for prompts)."""
        body = "" if text is None else str(text)
        self.log(tag, f"──── {title} ({len(body)} chars) ────\n{body}\n──── end {title} ────")

    def close(self) -> None:
        with _LOCK:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:
                pass
            self._fh = None


def get_session_logger() -> Optional[SessionLogger]:
    """Return the process-wide logger (None when never started)."""
    return _LOGGER


def start_session_log(workspace: Optional[str] = None,
                      path: Optional[Path] = None) -> SessionLogger:
    """Create (or replace) the process-wide session log file and return it."""
    global _LOGGER
    if path is None:
        base = Path(workspace) if workspace else Path.cwd()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = base / ".lollms" / "logs" / f"multi_agent_{stamp}.log"
    _LOGGER = SessionLogger(path)
    return _LOGGER


def stop_session_log() -> None:
    global _LOGGER
    if _LOGGER is not None:
        _LOGGER.close()
    _LOGGER = None
