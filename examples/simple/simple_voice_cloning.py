
"""Voice cloning demo (audio.cpp TTS) — clone a voice from a reference WAV.

Clones a target voice from a short reference audio clip and synthesises new
speech with it. **Only works with cloning-capable models** (e.g. ``chatterbox``
or ``qwen3_tts_base``). The script checks the configured model's `cloning`
capability first and tells you how to switch to a capable model if needed.

Usage:
    python examples/simple/simple_voice_cloning.py \
        --reference path/to/my_voice.wav \
        --text "This is a cloned voice." \
        --out output/cloned.wav

    # pick a specific cloning model explicitly
    python examples/simple/simple_voice_cloning.py --model chatterbox \
        --reference my_voice.wav --text "Hello in your voice"

How voice selection works with cloning:
  - Cloning models do NOT use preset voices (`voice_id`) — the target voice is
    defined by the reference clip (`--reference audio`), so `voice` is left empty.
  - Non-cloning models use a preset voice id instead (``tts.list_voices()``).
    See the README for the per-model voice rules.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ascii_colors import ASCIIColors

from lollms_client.lollms_config_cli_env import get_client_from_env


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clone a voice from a reference WAV with a cloning-capable audio.cpp model.",
    )
    parser.add_argument("--reference", required=True,
                        help="Path to the reference audio WAV that defines the target voice.")
    parser.add_argument("--text", required=True, help="Text to synthesize in the cloned voice.")
    parser.add_argument("--reference-text", default=None,
                        help="Transcript of the reference clip (optional, some models use it).")
    parser.add_argument("--model", default=None,
                        help="Cloning model to use (e.g. chatterbox, qwen3_tts_base).")
    parser.add_argument("--out", default="output/cloned.wav", help="Output WAV path.")
    parser.add_argument("--language", default=None, help="Language code.")
    return parser.parse_args(argv)


def _select_cloning_model(binding, requested: str | None) -> str | None:
    """Validates the model can clone; lists eligible models when it cannot."""
    try:
        eligible = binding.list_cloning_models()
    except Exception:
        eligible = []

    if requested:
        if eligible and requested not in eligible:
            ASCIIColors.warning(
                f"Model '{requested}' is not a known cloning model. "
                f"Cloning-capable models: {', '.join(eligible)}"
            )
        return requested

    if not eligible:
        raise RuntimeError(
            "No cloning-capable TTS model is available. Pick a cloning model from "
            "the zoo (e.g. chatterbox, qwen3_tts_base) and set --model."
        )
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        reference = Path(args.reference).expanduser()
        if not reference.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {reference}")

        client = get_client_from_env(create_tts=True)
        binding = getattr(client, "tts", None)
        if binding is None:
            raise RuntimeError(
                "No TTS binding is configured. Run the wizard and add an 'audio_cpp' "
                "TTS profile, then retry."
            )

        model = _select_cloning_model(binding, args.model)
        if not binding.supports_cloning(model):
            eligible = ", ".join(binding.list_cloning_models()) or "(none in zoo)"
            raise RuntimeError(
                "The selected TTS model does not support voice cloning. "
                f"Use a cloning model (e.g. {eligible})."
            )

        kwargs = {
            "reference_audio": str(reference),
            "reference_text": args.reference_text,
        }
        if model:
            kwargs["model"] = model
        if args.language:
            kwargs["language"] = args.language

        ASCIIColors.info(f"Cloning voice from: {reference.name}")
        audio = client.generate_audio(args.text, **kwargs)
        if not isinstance(audio, (bytes, bytearray)):
            audio = getattr(audio, "audio", None) or getattr(audio, "audio_data", None) or audio
        if not isinstance(audio, (bytes, bytearray)):
            raise RuntimeError(
                f"The TTS binding returned an unexpected payload type: {type(audio).__name__}"
            )

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(audio))

        ASCIIColors.success(f"Wrote {len(audio)} bytes to {out_path.resolve()}")
        hud = ""
        try:
            hud = binding.format_hud()
        except Exception:
            hud = ""
        if hud:
            bar = "─" * 42
            print(f"\n┌{bar}┐")
            print(f"│  {'VOICE CLONE INFO'.ljust(len(bar) - 3)}│")
            print(f"├{bar}┤")
            for line in hud.splitlines():
                print(f"│  {line.ljust(len(bar) - 3)}│")
            print(f"└{bar}┘")
        return 0
    except FileNotFoundError as exc:
        ASCIIColors.error(str(exc))
        return 2
    except KeyboardInterrupt:
        ASCIIColors.warning("Interrupted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"Voice cloning failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
