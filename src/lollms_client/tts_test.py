
"""TTS smoke test — synthesize user text through the configured TTS binding.

Usage::

    python -m lollms_client.tts_test "Hello from the speech test"
    python -m lollms_client.tts_test "Custom file" --out out/test.wav --voice af_heart
    python -m lollms_client.tts_test "Use a profile" --profile "local tts"

What it exercises (the exact path a chat ``<synthesize_speech>`` tag takes):
  1. build a ``LollmsClient`` from the active configuration,
  2. lazy-mount the TTS binding (``ensure_tts()`` — default profile, else first),
  3. call ``generate_speech(text)`` on the live binding,
  4. write the audio bytes to disk and report the result.

Exit code 0 on success, 1 on any failure — with the real blocker printed
(``_binding_init_errors['tts']``), so a broken binding is diagnosable in one run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_TEXT = "Hello! This is a text-to-speech test through the LoLLMS TTS binding."
DEFAULT_OUT = "tts_test_output.wav"
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def _build_client(profile: Optional[str] = None) -> Any:
    """Create a client from the active config with the TTS binding requested."""
    from lollms_client.lollms_config_cli_env import get_client_from_env

    return get_client_from_env(
        create_llm=False,
        create_tts=True,
        run_wizard_if_fail=False,
    )


def _describe_failure(client: Any) -> str:
    """Return the most actionable explanation available for a missing TTS."""
    errors = getattr(client, "_binding_init_errors", None)
    if isinstance(errors, dict) and errors.get("tts"):
        return f"TTS binding failed to initialize: {errors['tts']}"
    registry = getattr(client, "tts_model_profiles_registry", None)
    if registry:
        names = ", ".join(str(k) for k in registry.keys()) or "(no profiles)"
        return (
            f"a TTS profile is registered ({names}) but its binding could not be mounted — "
            f"check the binding settings for each profile."
        )
    return (
        "no TTS binding or profile is configured. Add a TTS binding in the config "
        "(for audio_cpp: `python -m lollms_client.tts_bindings.audio_cpp setup`)."
    )


def _extract_audio_bytes(result: Any) -> bytes:
    """Normalize the many shapes a TTS binding may return into raw bytes."""
    import base64
    import re

    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if isinstance(result, str) and result.strip():
        return base64.b64decode(re.sub(r"^data:audio/[^;]+;base64,", "", result.strip()))
    if isinstance(result, dict):
        for key in ("audio", "audio_bytes", "bytes", "data", "b64"):
            value = result.get(key)
            if isinstance(value, (bytes, bytearray)):
                return bytes(value)
            if isinstance(value, str) and value.strip():
                return base64.b64decode(re.sub(r"^data:audio/[^;]+;base64,", "", value.strip()))
    return b""


def generate_test_audio(
    text: str,
    out_path: str = DEFAULT_OUT,
    voice: Optional[str] = None,
    profile: Optional[str] = None,
) -> int:
    """Synthesize ``text`` through the configured TTS binding. Returns an exit code."""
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

    if not (text or "").strip():
        ASCIIColors.error("No text supplied to synthesize.")
        return 1

    try:
        client = _build_client(profile)
    except Exception as exc:
        ASCIIColors.error(f"Could not build a LollmsClient from the active config: {exc}")
        return 1

    # Lazy-mount exactly like the chat media handlers do.
    ensure = getattr(client, "ensure_tts", None)
    if callable(ensure):
        try:
            ensure(profile) if profile else ensure()
        except Exception as exc:
            ASCIIColors.warning(f"ensure_tts() raised: {exc}")

    tts = getattr(client, "tts", None)
    # Canonical TTS method is `generate_audio`; `generate_speech` is the
    # historical alias (bridged on LollmsTTSBinding). Accept either.
    tts_generate = None
    if tts is not None:
        tts_generate = (
            getattr(tts, "generate_speech", None)
            or getattr(tts, "generate_audio", None)
        )
    if tts is None or not callable(tts_generate):
        ASCIIColors.error(f"TTS unavailable — {_describe_failure(client)}")
        return 1

    call_kwargs: Dict[str, Any] = {}
    if voice:
        call_kwargs["voice"] = voice

    ASCIIColors.info(f"Synthesizing {len(text)} char(s) via {type(tts).__name__}...")
    try:
        result = tts_generate(text, **call_kwargs)
    except Exception as exc:
        ASCIIColors.error(f"TTS generation raised: {exc}")
        return 1

    audio = _extract_audio_bytes(result)
    if not audio:
        ASCIIColors.error("The TTS binding returned no audio data.")
        return 1

    out = Path(out_path)
    if out.suffix.lower() not in AUDIO_EXTS:
        out = out.with_suffix(".wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio)

    ASCIIColors.success(
        f"OK — wrote {len(audio)} bytes to {out.resolve()}"
    )
    return 0


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lollms_client.tts_test",
        description="Synthesize a sentence with the configured TTS binding (smoke test).",
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=DEFAULT_TEXT,
        help="Text to speak (default: a built-in sample sentence).",
    )
    parser.add_argument(
        "--out", "-o",
        default=DEFAULT_OUT,
        help=f"Output audio file (default: {DEFAULT_OUT}).",
    )
    parser.add_argument("--voice", "-v", default=None, help="Optional voice name/id.")
    parser.add_argument(
        "--profile", "-p", default=None,
        help="Optional TTS profile alias to mount instead of the default/first.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = _parse_args(argv)
    return generate_test_audio(
        text=args.text,
        out_path=args.out,
        voice=args.voice,
        profile=args.profile,
    )


if __name__ == "__main__":
    sys.exit(main())
