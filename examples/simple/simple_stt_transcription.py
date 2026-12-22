
"""Minimal speech-to-text transcription using the DEFAULT lollms_client configuration.

Loads the STT binding you configured with the wizard (`get_client_from_env`) and
transcribes an audio file — no binding-specific parameters are hardcoded.

Usage:
    python examples/simple/simple_stt_transcription.py --audio speech.wav
    python examples/simple/simple_stt_transcription.py --audio speech.wav --model qwen3_asr
    python examples/simple/simple_stt_transcription.py --audio speech.wav --timestamp --out output/transcript.txt

The binding and its model come from your saved config (`~/.lollms/config.yaml`,
a project-local `.lollms_code/config.yaml`, or `$LOLLMS_CONFIG_FILE`). Configure
the `audio_cpp` STT binding with the wizard once if you have not already:

    python -m lollms_client.lollms_config.cli
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ascii_colors import ASCIIColors

from lollms_client.lollms_config_cli_env import get_client_from_env


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file with the default configured STT binding.",
    )
    parser.add_argument("--audio", default=None, help="Path to the audio file to transcribe.")
    parser.add_argument("--mic", action="store_true",
                        help="Record from the microphone instead of --audio.")
    parser.add_argument("--mic-seconds", type=float, default=6.0,
                        help="Microphone recording length in seconds (0 = until Enter).")
    parser.add_argument("--model", default=None, help="Optional STT model override.")
    parser.add_argument("--language", default=None, help="Language code (default: binding/auto).")
    parser.add_argument("--timestamp", action="store_true", help="Prefix lines with [HH:MM:SS].")
    parser.add_argument("--diarize", action="store_true", help="Enable speaker diarization if supported.")
    parser.add_argument("--out", default=None,
                        help="Optional transcript output file (e.g. output/transcript.txt).")
    return parser.parse_args(argv)


def _resolve_stt_binding(client):
    """Returns the active STT binding, or raises a clear, actionable error."""
    binding = getattr(client, "stt", None)
    if binding is None:
        raise RuntimeError(
            "No STT binding is configured. Run the wizard and add an 'audio_cpp' "
            "STT profile, then retry."
        )
    return binding


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    temp_mic_path: Path | None = None
    try:
        if args.mic:
            from _mic import record_to_wav

            secs = None if (args.mic_seconds or 0) <= 0 else args.mic_seconds
            ASCIIColors.info("Recording from the microphone...")
            temp_mic_path = record_to_wav(seconds=secs)
            audio_path = temp_mic_path
        else:
            if not args.audio:
                raise FileNotFoundError("Provide --audio PATH or --mic to record from the microphone.")
            audio_path = Path(args.audio).expanduser()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # ``create_stt=True`` is required: get_client_from_env() treats every
        # non-LLM modality as opt-in (None -> False).
        client = get_client_from_env(create_stt=True)
        binding = _resolve_stt_binding(client)
        ASCIIColors.info(f"Active STT binding: {type(binding).__name__}")

        kwargs = {}
        if args.model:
            kwargs["model"] = args.model
        if args.language:
            kwargs["language"] = args.language

        import time as _time

        started = _time.perf_counter()
        text = client.transcribe_audio(
            str(audio_path),
            timestamp=args.timestamp,
            **kwargs,
        )
        elapsed = _time.perf_counter() - started

        if not isinstance(text, str):
            text = str(text)

        ASCIIColors.success(f"Transcribed in {elapsed:.2f}s ({len(text)} chars):")
        print("\n" + (text or "(empty transcript)"))

        if args.out:
            out_file = Path(args.out)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(text, encoding="utf-8")
            ASCIIColors.success(f"Wrote transcript to {Path(args.out).resolve()}")
        return 0
    except FileNotFoundError as exc:
        ASCIIColors.error(str(exc))
        return 2
    except KeyboardInterrupt:
        ASCIIColors.warning("Interrupted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"STT transcription failed: {exc}")
        return 1
    finally:
        if temp_mic_path is not None:
            try:
                temp_mic_path.unlink(missing_ok=True)
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
