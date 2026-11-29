
"""
Example: Interactive Speech-to-Text (STT) transcription with a `tqdm` progress bar.

Prompts the user for an audio file path and the generation options
(engine, model, timestamp toggle, time granularity, diarization), then
transcribes the audio through the unified Lollms-Client STT abstraction
while a `tqdm` bar tracks progress. The final transcript is printed using
the requested output format.

Non-interactive usage (all options are also CLI flags):

    python examples/simple/stt_transcription_example.py \
        --binding whisper --model base --audio path/to/file.mp3 \
        --timestamp --granularity milliseconds

Requirements:
    pip install lollms-client tqdm
    (The chosen STT engine may pull extra dependencies on first use,
     e.g. openai-whisper / torch for the 'whisper' binding.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ascii_colors import ASCIIColors

from lollms_client.lollms_stt_binding import (
    TIME_GRANULARITY_MILLISECONDS,
    TIME_GRANULARITY_SECONDS,
    LollmsSTTBindingManager,
)

_VALID_GRANULARITIES = {TIME_GRANULARITY_SECONDS, TIME_GRANULARITY_MILLISECONDS}


def _prompt(text: str, default: str | None = None) -> str:
    """Prompt the user for a value, returning ``default`` on empty/EOF input."""
    suffix = f" [{default}]" if default is not None else ""
    try:
        raw = input(f"{text}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default or ""
    return raw or (default or "")


def _prompt_bool(text: str, default: bool = False) -> bool:
    """Prompt for a yes/no answer."""
    default_hint = "Y/n" if default else "y/N"
    raw = _prompt(f"{text} ({default_hint})", default="y" if default else "n").lower()
    return raw in ("y", "yes", "true", "1", "o", "oui")


def _collect_options_interactively(args: argparse.Namespace) -> argparse.Namespace:
    """Fill any option the user did not pass on the command line."""
    if not args.audio:
        args.audio = _prompt("Path to the audio file")

    if not args.binding:
        args.binding = _prompt("STT engine (binding)", default="whisper")

    if not args.model:
        args.model = _prompt("Model name (blank = engine default)", default="") or None

    if args.timestamp is None:
        args.timestamp = _prompt_bool("Enable timestamps?", default=False)

    if not args.granularity:
        args.granularity = _prompt(
            "Time granularity ('seconds' or 'milliseconds')",
            default=TIME_GRANULARITY_SECONDS,
        )

    if args.diarize is None:
        args.diarize = _prompt_bool("Enable speaker diarization?", default=False)

    if args.diarize and not args.participants:
        raw = _prompt("Participant names (comma-separated, blank = auto)", default="")
        if raw:
            args.participants = [p.strip() for p in raw.split(",") if p.strip()]

    return args


def _validate_options(args: argparse.Namespace) -> None:
    """Fail fast on invalid input before doing any heavy work."""
    if not args.audio:
        raise ValueError("An audio file path is required.")

    audio_path = Path(args.audio)
    if not audio_path.exists() or not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")

    if args.granularity not in _VALID_GRANULARITIES:
        raise ValueError(
            f"Invalid time granularity '{args.granularity}'. "
            f"Choose from {sorted(_VALID_GRANULARITIES)}."
        )


def _build_binding(args: argparse.Namespace):
    """Instantiate the requested STT binding via the manager.

    ``reap_on_start=True`` asks the binding to terminate any stale daemon on
    its host:port during construction, so a fresh one always runs the current
    code. This is safe for every binding: those that do not understand the
    kwarg simply ignore it.
    """
    manager = LollmsSTTBindingManager()
    binding = manager.create_binding(
        binding_name=args.binding,
        model_name=args.model,
        reap_on_start=args.reap,
    )
    if binding is None:
        available = manager.get_available_bindings()
        raise RuntimeError(
            f"Could not create STT binding '{args.binding}'. "
            f"Available bindings: {available}"
        )
    return binding


def _reap_pending_server(binding, args: argparse.Namespace) -> None:
    """Best-effort: kill any daemon already listening before we transcribe.

    Belt-and-suspenders on top of ``reap_on_start``: also covers bindings that
    accept the kwarg but spawn asynchronously, or engines whose daemon is
    started lazily on first use. No-op for bindings without a ``reap`` method.
    """
    if not args.reap:
        return
    reap = getattr(binding, "reap", None)
    if callable(reap):
        try:
            result = reap()
            ASCIIColors.info(f"Reap: {result.get('message', result)}")
        except Exception as exc:  # noqa: BLE001 - reaping is best-effort
            ASCIIColors.warning(f"Could not reap pending server: {exc}")



def _run_transcription(binding, args: argparse.Namespace, progress_callback) -> str:
    """Dispatch to the right method depending on the diarize option."""
    if args.diarize:
        return binding.transcribe_diarized_text(
            args.audio,
            participants=args.participants,
            model=args.model,
            progress_callback=progress_callback,
            timestamp=bool(args.timestamp),
            time_granularity=args.granularity,
        )
    return binding.transcribe_audio(
        args.audio,
        model=args.model,
        progress_callback=progress_callback,
        timestamp=bool(args.timestamp),
        time_granularity=args.granularity,
    )


def _transcribe_with_progress(binding, args: argparse.Namespace) -> str:
    """Run transcription while driving a tqdm progress bar."""
    try:
        from tqdm import tqdm
    except ImportError:
        ASCIIColors.warning(
            "tqdm is not installed; progress will not be shown. "
            "Install it with 'pip install tqdm'."
        )
        return _run_transcription(binding, args, progress_callback=None)

    bar = tqdm(total=100, desc="Transcribing", unit="%", dynamic_ncols=True)

    def on_progress(fraction: float, info: str | None) -> None:
        """Map the binding's [0..1] fraction onto the tqdm bar."""
        try:
            bar.n = int(max(0.0, min(1.0, fraction)) * 100)
            if info:
                bar.set_postfix_str(info)
            bar.refresh()
        except Exception as exc:  # noqa: BLE001 - progress display is best-effort
            # A progress-display failure must never abort transcription.
            ASCIIColors.warning(f"Progress display error: {exc}")

    try:
        return _run_transcription(binding, args, progress_callback=on_progress)
    finally:
        bar.n = 100
        bar.refresh()
        bar.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file with a tqdm progress bar.",
    )
    parser.add_argument("--audio", help="Path to the audio file.")
    parser.add_argument("--binding", help="STT engine/binding name (e.g. 'whisper').")
    parser.add_argument("--model", help="Model name (blank = engine default).")
    parser.add_argument(
        "--timestamp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Prefix each line with its [HH:MM:SS] offset.",
    )
    parser.add_argument(
        "--granularity",
        choices=[TIME_GRANULARITY_SECONDS, TIME_GRANULARITY_MILLISECONDS],
        help="Timestamp resolution.",
    )
    parser.add_argument(
        "--diarize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable speaker diarization.",
    )
    parser.add_argument(
        "--participants",
        nargs="*",
        help="Speaker names in order of appearance (for diarization).",
    )
    parser.add_argument(
        "--reap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Kill any pending STT daemon on start so a fresh one runs the "
            "current code (default: enabled). Use --no-reap to reuse a running "
            "shared daemon."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        args = _collect_options_interactively(args)
        _validate_options(args)

        ASCIIColors.info(
            f"Engine={args.binding or 'default'}  Model={args.model or 'default'}  "
            f"Timestamp={args.timestamp}  Granularity={args.granularity}  "
            f"Diarize={args.diarize}"
        )

        binding = _build_binding(args)
        _reap_pending_server(binding, args)
        transcript = _transcribe_with_progress(binding, args)

        print("\n" + "=" * 60)
        ASCIIColors.success("Transcript:")
        print("=" * 60)
        print(transcript if transcript.strip() else "[No speech detected]")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        ASCIIColors.error(str(exc))
        return 2
    except KeyboardInterrupt:
        ASCIIColors.warning("Interrupted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"Transcription failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
