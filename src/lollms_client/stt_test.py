
"""STT transcription command — turn a WAV file into a .txt/.md transcript.

Usage::

    python -m lollms_client.stt_test meeting.wav
    python -m lollms_client.stt_test meeting.wav --timestamps
    python -m lollms_client.stt_test meeting.wav --diarize --participants Alice,Bob
    python -m lollms_client.stt_test meeting.wav --timestamps --diarize --format md

Options are orthogonal:
  --timestamps   prefix each line with its [HH:MM:SS] offset
  --diarize      group turns into ``<Speaker N>`` blocks
  --format md    emit a Markdown document (default: txt, same path extension)

What it exercises (the same path a chat STT turn takes):
  1. build a ``LollmsClient`` from the active configuration,
  2. lazy-mount the STT binding (``ensure_stt()``),
  3. transcribe the audio (diarized or flat),
  4. compose the transcript with the requested toggles and write it to disk.

Exit code 0 on success, 1 on failure — printing the real blocker.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm")
DEFAULT_FORMAT = "txt"


def _build_client() -> Any:
    """Create a client from the active config with the STT binding requested."""
    from lollms_client.lollms_config_cli_env import get_client_from_env

    return get_client_from_env(
        create_llm=False,
        create_stt=True,
        run_wizard_if_fail=False,
    )


def _describe_failure(client: Any) -> str:
    """Return the most actionable explanation available for a missing STT."""
    errors = getattr(client, "_binding_init_errors", None)
    if isinstance(errors, dict) and errors.get("stt"):
        return f"STT binding failed to initialize: {errors['stt']}"
    registry = getattr(client, "stt_model_profiles_registry", None)
    if registry:
        names = ", ".join(str(k) for k in registry.keys()) or "(no profiles)"
        return (
            f"an STT profile is registered ({names}) but its binding could not be mounted — "
            f"check the binding settings for each profile."
        )
    return (
        "no STT binding or profile is configured. Add an STT binding in the config "
        "(for whisper: install the whisper server via the binding's CLI)."
    )


def _resolve_stt_binding(client: Any, profile: Optional[str] = None) -> Any:
    """Mount (if needed) and return the live STT binding."""
    getter = getattr(client, "get_modality_binding", None)
    if callable(getter):
        try:
            binding = getter("stt", profile)
            if binding is not None:
                return binding
        except Exception:
            pass
    ensure = getattr(client, "ensure_stt", None)
    if callable(ensure):
        try:
            ensure(profile) if profile else ensure()
        except TypeError:
            try:
                ensure()
            except Exception:
                pass
        except Exception:
            pass
    return getattr(client, "stt", None)


def _compose(segments: List[Dict[str, Any]], *, timestamp: bool, diarize: bool,
             granularity: str) -> str:
    from lollms_client.lollms_stt_binding import compose_transcript

    return compose_transcript(
        segments,
        timestamp=timestamp,
        granularity=granularity,
        diarize=diarize,
    )


def transcribe_file(
    audio_path: str,
    *,
    out_path: Optional[str] = None,
    fmt: str = DEFAULT_FORMAT,
    timestamps: bool = False,
    diarize: bool = False,
    granularity: str = "seconds",
    participants: Optional[List[str]] = None,
    profile: Optional[str] = None,
    model: Optional[str] = None,
) -> int:
    """Transcribe ``audio_path`` into a transcript file. Returns an exit code."""
    try:
        from ascii_colors import ASCIIColors
    except Exception:  # pragma: no cover - colouring is optional
        class _Plain:  # type: ignore
            @staticmethod
            def info(msg): print(msg)
            @staticmethod
            def success(msg): print(msg)
            @staticmethod
            def warning(msg): print(msg)
            @staticmethod
            def error(msg): print(msg)
        ASCIIColors = _Plain  # type: ignore

    source = Path(audio_path)
    if not source.is_file():
        ASCIIColors.error(f"Audio file not found: {source}")
        return 1

    try:
        client = _build_client()
    except Exception as exc:
        ASCIIColors.error(f"Could not build a LollmsClient from the active config: {exc}")
        return 1

    stt = _resolve_stt_binding(client, profile)
    if stt is None or not (
        callable(getattr(stt, "transcribe_audio", None))
        or callable(getattr(stt, "transcribe_audio_with_diarization", None))
    ):
        ASCIIColors.error(f"STT unavailable — {_describe_failure(client)}")
        return 1

    fmt = (fmt or DEFAULT_FORMAT).lower().lstrip(".")
    if fmt not in ("txt", "md"):
        fmt = DEFAULT_FORMAT

    # ── Transcribe ────────────────────────────────────────────────────────────
    try:
        if diarize:
            segments = stt.transcribe_audio_with_diarization(
                str(source),
                participants=participants,
                model=model,
            )
            if not isinstance(segments, list):
                segments = []
            text = _compose(
                segments,
                timestamp=timestamps,
                diarize=True,
                granularity=granularity,
            )
        else:
            text = stt.transcribe_audio(
                str(source),
                model=model,
                timestamp=timestamps,
                time_granularity=granularity,
            )
            text = (text or "").strip()
    except Exception as exc:
        ASCIIColors.error(f"Transcription failed: {exc}")
        return 1

    if not text:
        ASCIIColors.warning("Transcription produced no text.")
        return 1

    # ── Write output ──────────────────────────────────────────────────────────
    if out_path:
        out = Path(out_path)
        if out.suffix.lower() not in (".txt", ".md"):
            out = out.with_suffix(f".{fmt}")
    else:
        out = source.with_suffix(f".{fmt}")

    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "md":
        header = f"# Transcript — {source.name}\n\n"
        if diarize:
            header += "_Diarized_\n\n"
        payload = header + text + "\n"
    else:
        payload = text + "\n"

    try:
        out.write_text(payload, encoding="utf-8")
    except Exception as exc:
        ASCIIColors.error(f"Could not write transcript to {out}: {exc}")
        return 1

    ASCIIColors.success(
        f"OK — wrote {len(payload)} chars to {out.resolve()}"
    )
    return 0


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lollms_client.stt_test",
        description="Transcribe a WAV/audio file with the configured STT binding.",
    )
    parser.add_argument("audio", help="Path to the audio file (e.g. speech.wav).")
    parser.add_argument(
        "--out", "-o", default=None,
        help="Output transcript path (default: alongside the audio, same stem).",
    )
    parser.add_argument(
        "--format", "-f", dest="fmt", default=DEFAULT_FORMAT,
        choices=("txt", "md"),
        help=f"Output format (default: {DEFAULT_FORMAT}).",
    )
    parser.add_argument(
        "--timestamps", "-t", action="store_true",
        help="Prefix each line with its [HH:MM:SS] offset.",
    )
    parser.add_argument(
        "--diarize", "-d", action="store_true",
        help="Group turns by speaker into <Speaker N> blocks.",
    )
    parser.add_argument(
        "--granularity", "-g", default="seconds",
        choices=("seconds", "milliseconds"),
        help="Timestamp granularity (default: seconds).",
    )
    parser.add_argument(
        "--participants", "-p", default=None,
        help="Comma-separated speaker names in order of appearance (for diarization).",
    )
    parser.add_argument(
        "--profile", default=None,
        help="Optional STT profile alias to mount instead of the default/first.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Optional STT model name to force.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = _parse_args(argv)
    participants = (
        [p.strip() for p in args.participants.split(",") if p.strip()]
        if args.participants
        else None
    )
    return transcribe_file(
        args.audio,
        out_path=args.out,
        fmt=args.fmt,
        timestamps=args.timestamps,
        diarize=args.diarize,
        granularity=args.granularity,
        participants=participants,
        profile=args.profile,
        model=args.model,
    )


if __name__ == "__main__":
    sys.exit(main())
