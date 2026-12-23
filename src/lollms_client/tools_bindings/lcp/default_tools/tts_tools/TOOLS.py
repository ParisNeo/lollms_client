"""Text-to-speech toolset.

Library slug: ``tts_tools``. Replaces ``chat(enable_tts=True)``. Opt-in via
``from_handbag(..., expose_builtin_tools=["tts_tools"])``.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_tts(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "tts", None) is not None:
        return env.tts
    if client is not None:
        return getattr(client, "tts", None)
    return None


def tool_text_to_speech(
    text: Optional[str] = None,
    voice: Optional[str] = None,
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Synthesize speech from text using the active TTS binding.

    Args:
        text: The text to synthesize.
        voice: Optional target voice name (binding-defined).
    Returns:
        dict with keys: success, output (saved audio path), error (when success is False).
    """
    # Self-heal: the model can emit an argument-less call (<tool_text_to_speech/>);
    # coerce a missing/empty text into a clean error dict instead of a TypeError.
    text = text if isinstance(text, str) else ""
    if not text.strip():
        return {"success": False, "error": "TTS failed: no text provided to synthesize."}
    tts = _resolve_tts(env=env, client=lollms_client_instance)
    if tts is None:
        return {"success": False, "error": "No TTS binding configured."}
    try:
        kwargs = {"text": text}
        if voice:
            kwargs["voice"] = voice
        result = tts.generate_audio(**kwargs) if hasattr(tts, "generate_audio") else tts.text_to_speech(**kwargs)
        audio_data = getattr(result, "audio", None) or getattr(result, "audio_data", None) or result
        workspace = Path(getattr(env, "workspace_path", ".")) if env else Path(".")
        workspace.mkdir(parents=True, exist_ok=True)
        out_path = workspace / f"speech_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        if isinstance(audio_data, (bytes, bytearray)):
            out_path.write_bytes(bytes(audio_data))
            return {"success": True, "output": str(out_path)}
        return {"success": True, "output": str(audio_data)[:200]}
    except Exception as exc:
        return {"success": False, "error": f"TTS failed: {exc}"}