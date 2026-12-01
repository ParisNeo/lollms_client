"""Song generation toolset (music + lyrics).

Library slug: ``song_tools``. Opt-in via
``from_handbag(..., expose_builtin_tools=["song_tools"])``.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_song(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "ttm", None) is not None:
        ttm = env.ttm
        if hasattr(ttm, "generate_song"):
            return ttm
    if client is not None:
        ttm = getattr(client, "ttm", None)
        if ttm is not None and hasattr(ttm, "generate_song"):
            return ttm
    return None


def tool_generate_song(
    lyrics: str,
    style: str = "",
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Generate a song (lyrics + music) using the active song-capable TTM binding.

    Args:
        lyrics: Song lyrics.
        style: Optional style hint (e.g. "pop", "jazz").
    Returns:
        dict with keys: success, output (saved audio path), error (when success is False).
    """
    song = _resolve_song(env=env, client=lollms_client_instance)
    if song is None:
        return {"success": False, "error": "No song-capable TTM binding configured."}
    try:
        result = song.generate_song(lyrics=lyrics, style=style) if style else song.generate_song(lyrics=lyrics)
        audio_data = getattr(result, "audio", None) or getattr(result, "audio_data", None) or result
        workspace = Path(getattr(env, "workspace_path", ".")) if env else Path(".")
        workspace.mkdir(parents=True, exist_ok=True)
        out_path = workspace / f"song_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        if isinstance(audio_data, (bytes, bytearray)):
            out_path.write_bytes(bytes(audio_data))
            return {"success": True, "output": str(out_path)}
        return {"success": True, "output": str(audio_data)[:200]}
    except Exception as exc:
        return {"success": False, "error": f"Song generation failed: {exc}"}