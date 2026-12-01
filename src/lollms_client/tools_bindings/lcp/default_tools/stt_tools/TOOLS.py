"""Speech-to-text toolset.

Library slug: ``stt_tools``. Replaces ``chat(enable_stt=True)``. Opt-in via
``from_handbag(..., expose_builtin_tools=["stt_tools"])``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_stt(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "stt", None) is not None:
        return env.stt
    if client is not None:
        return getattr(client, "stt", None)
    return None


def tool_speech_to_text(
    audio_path: str,
    language: str = "",
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Transcribe an audio file to text using the active STT binding.

    Args:
        audio_path: Path to the audio file.
        language: Optional ISO language code hint.
    Returns:
        dict with keys: success, output (transcript), error (when success is False).
    """
    stt = _resolve_stt(env=env, client=lollms_client_instance)
    if stt is None:
        return {"success": False, "error": "No STT binding configured."}
    src = Path(audio_path)
    if not src.is_file():
        return {"success": False, "error": f"Audio file not found: {audio_path}"}
    try:
        kwargs = {"audio_path": str(src)}
        if language:
            kwargs["language"] = language
        if hasattr(stt, "transcribe"):
            result = stt.transcribe(**kwargs)
        elif hasattr(stt, "speech_to_text"):
            result = stt.speech_to_text(**kwargs)
        else:
            return {"success": False, "error": "STT binding has no transcribe/speech_to_text method."}
        text = getattr(result, "text", None) or str(result)
        return {"success": True, "output": text}
    except Exception as exc:
        return {"success": False, "error": f"STT failed: {exc}"}