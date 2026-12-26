"""Speech-to-text toolset.

Library slug: ``stt_tools``. Replaces ``chat(enable_stt=True)``. Opt-in via
``from_handbag(..., expose_builtin_tools=["stt_tools"])``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_stt(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    """Return the live STT binding, lazy-mounting it when possible."""
    if env is not None and getattr(env, "stt", None) is not None:
        return env.stt
    if client is not None:
        getter = getattr(client, "get_modality_binding", None)
        if callable(getter):
            try:
                binding = getter("stt")
                if binding is not None:
                    return binding
            except Exception:
                pass
        ensure = getattr(client, "ensure_stt", None)
        if callable(ensure):
            try:
                ensure()
            except Exception:
                pass
        return getattr(client, "stt", None)
    return None


def _transcribe(stt: Any, audio_path: str, *, diarize: bool = False,
                timestamp: bool = False, granularity: str = "seconds",
                language: str = "", participants: Optional[list] = None) -> str:
    """Call the STT binding's canonical API (``transcribe_audio``).

    Real bindings (whisper, audio_cpp, …) expose ``transcribe_audio`` and
    ``transcribe_audio_with_diarization`` — NOT ``transcribe``/``speech_to_text``
    (the historical names this tool used to probe, which always failed).
    """
    from pathlib import Path as _Path

    if diarize and callable(getattr(stt, "transcribe_audio_with_diarization", None)):
        segments = stt.transcribe_audio_with_diarization(
            audio_path,
            participants=participants,
            **({"language": language} if language else {}),
        )
        if not isinstance(segments, list):
            segments = []
        from lollms_client.lollms_stt_binding import compose_transcript
        return compose_transcript(
            segments, timestamp=timestamp, granularity=granularity, diarize=True)

    call_kwargs = {"timestamp": timestamp, "time_granularity": granularity}
    if language:
        call_kwargs["language"] = language
    for method_name in ("transcribe_audio", "speech_to_text", "transcribe"):
        method = getattr(stt, method_name, None)
        if callable(method):
            try:
                result = method(audio_path, **call_kwargs)
            except TypeError:
                # Legacy signature (audio=bytes instead of a path).
                result = method(audio=_Path(audio_path).read_bytes())
            return str(result or "")
    raise RuntimeError("STT binding exposes no transcribe_audio/speech_to_text method.")


def tool_speech_to_text(
    audio_path: str,
    language: str = "",
    timestamps: bool = False,
    diarize: bool = False,
    participants: str = "",
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Transcribe an audio file to text using the active STT binding.

    Args:
        audio_path: Path to the audio file.
        language: Optional ISO language code hint.
        timestamps: Prefix each line with its ``[HH:MM:SS]`` offset.
        diarize: Group turns by speaker into ``<Speaker N>`` blocks.
        participants: Comma-separated speaker names in order of appearance.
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
        names = [p.strip() for p in participants.split(",") if p.strip()] if participants else None
        text = _transcribe(
            stt, str(src),
            diarize=diarize, timestamp=timestamps, language=language,
            participants=names,
        )
        if not text.strip():
            return {"success": False, "error": "Transcription produced no text."}
        return {"success": True, "output": text, "transcript": text}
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