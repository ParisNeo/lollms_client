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


def tool_transcribe_stream(
    audio_path: str,
    language: str = "",
    decode_interval: float = 0.75,
    stability_rounds: int = 2,
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Transcribe audio through the real-time self-correcting pipeline.

    Replays a **16 kHz mono 16-bit PCM WAV** file through the same rolling
    window + self-correction engine used for live microphones, returning both
    the final transcript and the full event trace (partials, revisions and
    commits) so a caller can see how the transcription corrected itself.

    Use this instead of :func:`tool_speech_to_text` when the intermediate
    self-corrections matter (e.g. inspecting how a homophone got fixed).

    Args:
        audio_path: Path to a 16 kHz mono 16-bit PCM WAV file.
        language: Optional ISO language code hint.
        decode_interval: Seconds of audio between decodes (window cadence).
        stability_rounds: Agreeing decodes required before committing a phrase.
        env: Optional tool environment exposing an ``stt`` binding.
        lollms_client_instance: Optional client whose ``stt`` binding is used.

    Returns:
        dict with keys: success, output (final transcript), events (list of
        event dicts), event_count, error (when success is False).
    """
    stt = _resolve_stt(env=env, client=lollms_client_instance)
    if stt is None:
        return {"success": False, "error": "No STT binding configured."}
    src = Path(audio_path)
    if not src.is_file():
        return {"success": False, "error": f"Audio file not found: {audio_path}"}
    try:
        # Go through the binding so a binding with a native streaming engine
        # serves file replay too (the portable rolling-window layer is the
        # default implementation of stream_transcribe_file).
        events = [
            event.to_dict()
            for event in stt.stream_transcribe_file(
                str(src),
                chunk_seconds=decode_interval,
                decode_interval=decode_interval,
                stability_rounds=stability_rounds,
                language=language or None,
            )
        ]
    except Exception as exc:
        return {"success": False, "error": f"Streaming STT failed: {exc}"}
    finals = [event for event in events if event.get("kind") == "final"]
    transcript = finals[-1]["text"] if finals else ""
    return {
        "success": True,
        "output": transcript,
        "events": events,
        "event_count": len(events),
    }