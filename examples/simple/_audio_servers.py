
"""Shared audio.cpp STT/TTS servers for the voice assistant demo.

Thin wrapper that follows the **service-sharing doctrine**: instead of spawning
a brand-new private daemon per run on a random port, it asks each audio.cpp
binding to :meth:`ensure_server_is_running` — which *attaches* to an already
running ``audiocpp_server`` (on a stable, shared port) if one exists, or starts
one under a FileLock. The demo therefore reuses a daemon across runs and never
duplicates it.

Public API (unchanged from before — the demo drives this):
    ServerPool(tts_binding, stt_binding)  -> start() / close() / .tts / .stt
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 180.0) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class _BoundServer:
    """Thin request facade over a shared daemon discovered via a binding.

    Delegates the HTTP calls to the binding's shared-server descriptor, which
    knows the correct ``model`` id (the *family*, e.g. ``kokoro_tts``) the
    daemon advertises — not the binding profile name.
    """

    def __init__(self, binding: Any, role: str, status: str) -> None:
        self.binding = binding
        self.role = role
        self.status = status          # "attached" | "started"
        self.daemon = binding._shared_server()
        self.port = self.daemon.port
        self.base_url = self.daemon.base_url
        self.family = self.daemon.family

    def speech(self, text: str, voice: Optional[str] = None,
               timeout: float = 180.0) -> bytes:
        return self.daemon.speech(text, voice=voice, timeout=timeout)

    def transcribe(self, wav_path: Path, timeout: float = 180.0) -> str:
        return self.daemon.transcribe(wav_path, timeout=timeout)


class ServerPool:
    """Ensures the shared TTS and STT daemons are running (attach-or-start)."""

    def __init__(self, tts_binding: Any, stt_binding: Any) -> None:
        self._tts_binding = tts_binding
        self._stt_binding = stt_binding
        self.tts: Optional[_BoundServer] = None
        self.stt: Optional[_BoundServer] = None

    def start(self) -> "ServerPool":
        self.tts = self._ensure(self._tts_binding, "tts")
        self.stt = self._ensure(self._stt_binding, "stt")
        return self

    @staticmethod
    def _ensure(binding: Any, role: str) -> _BoundServer:
        status = binding.ensure_server_is_running()
        return _BoundServer(binding, role, status)

    def close(self) -> None:
        # Shared daemons are intentionally NOT shut down on exit: they are meant
        # to be reused by the next run (that is the whole point of sharing).
        self.tts = None
        self.stt = None

    def __enter__(self) -> "ServerPool":
        try:
            self.start()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
