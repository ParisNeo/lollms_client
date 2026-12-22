

"""Text-to-speech generation using the DEFAULT lollms_client configuration.

Loads the binding you configured with the wizard (`get_client_from_env`) and
synthesises speech — pick a preset voice, type your own text, or use the
``voice: text`` shorthand. With no arguments it runs interactively.

Usage:
    python examples/simple/simple_tts_generation.py
    python examples/simple/simple_tts_generation.py --text "Hello world" --out output/hello.wav
    python examples/simple/simple_tts_generation.py --voice af_heart --out output/hello.wav
    # shorthand: a leading "voice:" selects the voice
    python examples/simple/simple_tts_generation.py "am_adam: some text with that voice"
    # voice cloning (needs a cloning model, e.g. chatterbox or qwen3_tts_base):
    python examples/simple/simple_tts_generation.py --model chatterbox \
        --reference-audio my_voice.wav --text "Hello in my voice"

The binding, its model and its default voice come from your saved config
(`~/.lollms/config.yaml`, a project-local `.lollms_code/config.yaml`, or
`$LOLLMS_CONFIG_FILE`).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, List, Tuple

from ascii_colors import ASCIIColors

from lollms_client.lollms_config_cli_env import get_client_from_env

_VOICE_PREFIX_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*:\s+(.+)$")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate speech with the default configured TTS binding.",
    )
    parser.add_argument(
        "phrase",
        nargs="?",
        default=None,
        help="Text to synthesize. A leading 'voice: text' selects that voice.",
    )
    parser.add_argument("--text", default=None, help="Text to synthesize.")
    parser.add_argument(
        "--voice",
        default=None,
        help="Voice id to use (choices are listed; blank = the configured default).",
    )
    parser.add_argument("--model", default=None,
                        help="Model override (e.g. a cloning model like 'chatterbox').")
    parser.add_argument("--reference-audio", default=None,
                        help="WAV clip to clone the voice from (implies voice cloning).")
    parser.add_argument("--reference-text", default=None,
                        help="Transcript of the reference clip (optional).")
    parser.add_argument("--language", default=None, help="Language code (e.g. en-us, fr).")
    parser.add_argument("--out", default="output/tts_output.wav",
                        help="Output WAV path (default: output/tts_output.wav, git-ignored).")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Prompt for text and let you pick a preset voice.")
    return parser.parse_args(argv)


def _resolve_tts_binding(client):
    """Returns the active TTS binding, or raises a clear, actionable error."""
    binding = getattr(client, "tts", None)
    if binding is None:
        raise RuntimeError(
            "No TTS binding is configured. Run the wizard and add an 'audio_cpp' "
            "TTS profile, then retry."
        )
    return binding


def _split_voice_prefix(text: str, voices: List[str]) -> Tuple[str | None, str]:
    """Splits a leading ``voice: text`` shorthand when *voice* is a known voice."""
    m = _VOICE_PREFIX_RE.match(text or "")
    if not m:
        return None, text
    candidate, rest = m.group(1), m.group(2)
    if voices and candidate in voices:
        return candidate, rest
    return None, text


def _list_voices(binding) -> List[str]:
    try:
        return [str(v) for v in (binding.list_voices() or [])]
    except Exception:
        return []


def _prompt_interactive(voices: List[str]) -> Tuple[str, str | None]:
    """Prompts for a voice (optional) and the text to synthesize."""
    voice: str | None = None
    if voices:
        print("\nPreset voices:")
        for i, v in enumerate(voices, 1):
            print(f"  {i:>2}. {v}")
        sel = input("Choose a voice (number or name, Enter = default): ").strip()
        if sel:
            if sel.isdigit() and 1 <= int(sel) <= len(voices):
                voice = voices[int(sel) - 1]
            else:
                voice = sel
    text = input("Text to synthesize: ").strip()
    return text, voice


def _render_hud(binding) -> str:
    try:
        return binding.format_hud()
    except Exception:
        return ""


def _print_hud(hud: str) -> None:
    if not hud:
        return
    bar = "─" * 42
    print(f"\n┌{bar}┐")
    print(f"│  {'MODEL / GENERATION INFO'.ljust(len(bar) - 3)}│")
    print(f"├{bar}┤")
    for line in hud.splitlines():
        print(f"│  {line.ljust(len(bar) - 3)}│")
    print(f"└{bar}┘")


def _build_kwargs(voice: str | None, args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if voice:
        kwargs["voice"] = voice
    if args.model:
        kwargs["model"] = args.model
    if args.language:
        kwargs["language"] = args.language
    if args.reference_audio:
        ref = Path(args.reference_audio).expanduser()
        if not ref.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref}")
        kwargs["reference_audio"] = str(ref)
        if args.reference_text:
            kwargs["reference_text"] = args.reference_text
    return kwargs


def _generate_and_write(client, binding, text: str, kwargs: dict[str, Any], out_path: Path) -> None:
    import time as _time

    started = _time.perf_counter()
    audio = client.generate_audio(text, **kwargs)
    elapsed = _time.perf_counter() - started

    if not isinstance(audio, (bytes, bytearray)):
        audio = getattr(audio, "audio", None) or getattr(audio, "audio_data", None) or audio
    if not isinstance(audio, (bytes, bytearray)):
        raise RuntimeError(
            f"The TTS binding returned an unexpected payload type: {type(audio).__name__}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(audio))
    ASCIIColors.success(
        f"Wrote {len(audio)} bytes to {out_path.resolve()} in {elapsed:.2f}s"
    )
    _print_hud(_render_hud(binding))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        client = get_client_from_env(create_tts=True)
        binding = _resolve_tts_binding(client)
        ASCIIColors.info(f"Active TTS binding: {type(binding).__name__}")

        voices = _list_voices(binding)
        if voices:
            ASCIIColors.info(f"Available voices: {', '.join(voices[:24])}")

        # Resolve the text: explicit --text, positional phrase, or interactive.
        text = args.text
        if text is None and args.phrase is not None:
            text = args.phrase
        if text is None or args.interactive:
            text, picked_voice = _prompt_interactive(voices)
            if not args.voice and picked_voice:
                args.voice = picked_voice

        if not text or not str(text).strip():
            ASCIIColors.warning("No text provided — nothing to synthesize.")
            return 2

        # ``voice: text`` shorthand (unless --voice was given explicitly).
        voice = args.voice
        if voice is None:
            prefix_voice, text = _split_voice_prefix(text, voices)
            voice = prefix_voice

        if voice and voices and voice not in voices:
            ASCIIColors.warning(
                f"Voice '{voice}' is not in the model's voice list; "
                f"valid voices are: {', '.join(voices[:24])}"
            )

        kwargs = _build_kwargs(voice, args)
        _generate_and_write(client, binding, text, kwargs, Path(args.out))
        return 0
    except KeyboardInterrupt:
        ASCIIColors.warning("Interrupted by user.")
        return 130
    except FileNotFoundError as exc:
        ASCIIColors.error(str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"TTS generation failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
