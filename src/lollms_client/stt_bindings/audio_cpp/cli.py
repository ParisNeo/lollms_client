
"""Command-line interface for the audio_cpp STT binding.

Run as a module from the lollms_client source tree::

    python -m lollms_client.stt_bindings.audio_cpp check
    python -m lollms_client.stt_bindings.audio_cpp install-runtime
    python -m lollms_client.stt_bindings.audio_cpp download qwen3_asr
    python -m lollms_client.stt_bindings.audio_cpp transcribe --audio in.wav
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from . import AudioCppSTTBinding


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models-dir", default=None, help="Folder where ASR GGUF models are stored.")
    parser.add_argument("--root-dir", default=None, help="Folder where audiocpp_cli is installed.")
    parser.add_argument("--backend", default="auto",
                        help="best | cpu | cuda | hip | vulkan | metal | sycl | webgpu | auto")
    parser.add_argument("--device", type=int, default=None, help="Device index (0, 1, ...).")
    parser.add_argument("--device-name", default=None, help="Device name/substring (e.g. CUDA0).")
    parser.add_argument("--threads", type=int, default=None, help="CPU worker threads.")
    parser.add_argument("--language", default=None, help="Language code (default auto).")
    parser.add_argument("--model", default=None, help="Default ASR model id/name/path.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Emit binding trace.")


def _make_binding(args: argparse.Namespace) -> AudioCppSTTBinding:
    kwargs: Dict[str, Any] = {
        "backend": getattr(args, "backend", "auto") or "auto",
        "debug": bool(getattr(args, "verbose", False)),
    }
    if getattr(args, "models_dir", None):
        kwargs["models_path"] = args.models_dir
    if getattr(args, "root_dir", None):
        kwargs["root_path"] = args.root_dir
    if getattr(args, "model", None):
        kwargs["model_name"] = args.model
    if getattr(args, "device", None) is not None:
        kwargs["device"] = args.device
    if getattr(args, "device_name", None):
        kwargs["device_name"] = args.device_name
    if getattr(args, "threads", None) is not None:
        kwargs["threads"] = args.threads
    if getattr(args, "language", None):
        kwargs["language"] = args.language
    return AudioCppSTTBinding(**kwargs)


def _print_result(result: Any) -> int:
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status", True) else 1
    print(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lollms_client.stt_bindings.audio_cpp",
        description="Manage the audio.cpp STT (ASR) binding: runtime, models, transcription.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    _common(sub.add_parser("check", help="Report runtime/model readiness."))
    _common(sub.add_parser("install-runtime", help="Download & extract prebuilt audiocpp_cli."))
    _common(sub.add_parser("list-models", help="List installed ASR models."))
    p_dl = sub.add_parser("download", help="Download an ASR model from the zoo.")
    _common(p_dl)
    p_dl.add_argument("model_id", nargs="?", default="qwen3_asr", help="Zoo id to download.")
    _common(sub.add_parser("zoo", help="Print the ASR model zoo (JSON)."))

    p_tr = sub.add_parser("transcribe", help="Transcribe an audio file to text.")
    _common(p_tr)
    p_tr.add_argument("--audio", required=True, help="Path to the audio file (wav/mp3/...).")
    p_tr.add_argument("--out", default=None, help="Optional output text file path.")
    p_tr.add_argument("--timestamp", action="store_true", help="Prefix lines with [HH:MM:SS].")
    p_tr.add_argument("--diarize", action="store_true", help="Enable speaker diarization when supported.")

    _common(sub.add_parser("commands", help="Print the command catalogue (JSON)."))
    return parser


def _run(args: argparse.Namespace) -> int:
    binding = _make_binding(args)

    if args.command == "check":
        report = binding.check_installation()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report.get("ready") else 1

    if args.command == "install-runtime":
        return _print_result(binding.install_runtime(accelerator=args.backend))

    if args.command == "list-models":
        for name in binding.list_models():
            print(name)
        return 0

    if args.command == "zoo":
        print(json.dumps(binding.get_zoo(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "download":
        return _print_result(binding.download_model(args.model_id))

    if args.command == "transcribe":
        text = binding.transcribe_audio(
            args.audio,
            timestamp=args.timestamp,
            diarize=args.diarize,
        )
        if args.out:
            from pathlib import Path

            Path(args.out).write_text(text, encoding="utf-8")
            print(f"Wrote transcript to {args.out}")
        else:
            print(text)
        return 0

    if args.command == "commands":
        try:
            cmds = binding.get_command_help()
        except Exception:
            cmds = []
        print(json.dumps(cmds, indent=2, ensure_ascii=False))
        return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
