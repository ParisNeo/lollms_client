
"""Command-line interface for the audio_cpp TTS binding.

Run as a module from the lollms_client source tree::

    python -m lollms_client.tts_bindings.audio_cpp check
    python -m lollms_client.tts_bindings.audio_cpp install-runtime --backend auto
    python -m lollms_client.tts_bindings.audio_cpp list-devices
    python -m lollms_client.tts_bindings.audio_cpp list-models
    python -m lollms_client.tts_bindings.audio_cpp download kokoro_82m
    python -m lollms_client.tts_bindings.audio_cpp setup --model kokoro_82m
    python -m lollms_client.tts_bindings.audio_cpp synthesize --text "Hello" --out out.wav

Shared options are accepted after the subcommand:
    --models-dir <path>   Override the model storage folder.
    --backend <name>      cpu | cuda | vulkan | metal | auto
    -v / --verbose        Print the binding trace.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from ascii_colors import ASCIIColors

from . import AudioCppTTSBinding


def _print_result(result: Dict[str, Any]) -> int:
    ok = bool(result.get("status"))
    printer = ASCIIColors.success if ok else ASCIIColors.error
    printer(result.get("message", "(no message)"))
    for key in ("path", "models_dir"):
        if key in result and result[key]:
            print(f"  {key} = {result[key]}")
    return 0 if ok else 1


def _print_ready(report: Dict[str, Any]) -> None:
    ok = bool(report.get("ready"))
    (ASCIIColors.green if ok else ASCIIColors.red)(f"Ready: {'YES' if ok else 'NO'}")
    cli = report.get("cli") or {}
    print(f"  audiocpp_cli : {cli.get('path') or 'MISSING'}")
    models = report.get("models") or {}
    files = models.get("files") or []
    print(f"  models dir   : {models.get('dir')}")
    for name in files:
        print(f"    - {name}")
    deps = report.get("python_deps") or {}
    print("  python deps  : " + ", ".join(f"{k}={'OK' if v else 'MISSING'}" for k, v in deps.items()))
    missing = report.get("missing") or []
    if missing:
        print("  missing:")
        for item in missing:
            print(f"    - {item}")


def _progress(message: Dict[str, Any]) -> None:
    stage = message.get("stage", "?")
    text = message.get("message", "")
    if text:
        print(f"[{stage}] {text}")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models-dir", default=None, help="Folder where GGUF models are stored.")
    parser.add_argument("--root-dir", default=None, help="Folder where audiocpp_cli is installed.")
    parser.add_argument("--backend", default="auto",
                        help="best | cpu | cuda | hip/rocm | vulkan | metal | sycl | webgpu | auto")
    parser.add_argument("--device", type=int, default=None, help="Device index (0, 1, ...).")
    parser.add_argument("--device-name", default=None, help="Device name/substring (e.g. CUDA0).")
    parser.add_argument("--threads", type=int, default=None, help="CPU worker threads.")
    parser.add_argument("--model", default=None, help="Default model id/name/path.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Emit binding trace.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lollms_client.tts_bindings.audio_cpp",
        description="Install and run the audio.cpp local TTS engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    _common(sub.add_parser("check", help="Report what is installed and what is missing."))

    _common(sub.add_parser("install-runtime", help="Download a prebuilt audiocpp_cli for this host."))

    ld = sub.add_parser("list-devices", help="List detected hardware backends.")
    _common(ld)
    ld.add_argument("--json", action="store_true", help="Emit parsed device entries as JSON.")

    _common(sub.add_parser("list-models", help="List downloaded models and profiles."))

    _common(sub.add_parser("list-voices", help="List the voices of the active model."))

    dl = sub.add_parser("download", help="Download a model from the zoo or Hugging Face.")
    _common(dl)
    dl.add_argument("model_id", nargs="?", default=None, help="Zoo id or HF 'owner/repo[::file]'.")
    dl.add_argument("--force", action="store_true", help="Re-download even if present.")

    st = sub.add_parser("setup", help="One-shot: runtime + a model download.")
    _common(st)
    st.add_argument("model_id", nargs="?", default="kokoro_82m", help="Zoo id to download.")

    syn = sub.add_parser("synthesize", help="Generate speech from text.")
    _common(syn)
    syn.add_argument("text", nargs="?", default=None, help="Text to synthesize (or use --text-file).")
    syn.add_argument("--text-file", default=None, help="Read the text from a file.")
    syn.add_argument("--voice", default=None, help="Voice id.")
    syn.add_argument("--language", default=None, help="Language code.")
    syn.add_argument("--instruct", default=None, help="Voice-design instruction (task=vdes).")
    syn.add_argument("--task", default=None, help="tts | vdes | clon")
    syn.add_argument("--reference-audio", default=None, help="Voice-cloning reference WAV (implies task=clon).")
    syn.add_argument("--reference-text", default=None, help="Optional transcript of the reference clip.")
    syn.add_argument("--out", default="out.wav", help="Output WAV path.")

    zoo = sub.add_parser("zoo", help="Print the curated model catalogue.")
    _common(zoo)
    zoo.add_argument("--json", action="store_true", help="Emit raw JSON.")

    _common(sub.add_parser("commands", help="Print the binding command metadata as JSON."))
    return parser


def _make_binding(args: argparse.Namespace) -> AudioCppTTSBinding:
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
    return AudioCppTTSBinding(**kwargs)


def _run(args: argparse.Namespace) -> int:  # noqa: PLR0911
    if args.command == "commands":
        print(json.dumps(AudioCppTTSBinding().commands(), indent=2))
        return 0

    binding = _make_binding(args)

    if args.command == "check":
        report = binding.check_installation()
        _print_ready(report)
        return 0 if report["ready"] else 1

    if args.command == "install-runtime":
        return _print_result(binding.install_runtime(accelerator=args.backend, progress_callback=_progress))

    if args.command == "list-devices":
        res = binding.list_devices()
        if getattr(args, "json", False):
            print(json.dumps(res.get("items", []), indent=2))
            return 0 if res.get("status") else 1
        return _print_result(res)

    if args.command == "list-models":
        for name in binding.list_models():
            print(name)
        return 0

    if args.command == "list-voices":
        for voice in binding.list_voices(model=args.model):
            print(voice)
        return 0

    if args.command == "download":
        if not args.model_id:
            ASCIIColors.error("provide a model id (zoo id or HF owner/repo)")
            return 2
        return _print_result(binding.download_model(args.model_id, force=args.force, progress_callback=_progress))

    if args.command == "setup":
        result = binding.setup(args.model_id, accelerator=args.backend, progress_callback=_progress)
        _print_result(result)
        if "ready" in result:
            _print_ready(result["ready"])
        return 0 if result.get("status") else 1

    if args.command == "synthesize":
        text = args.text
        if args.text_file:
            text = Path(args.text_file).read_text(encoding="utf-8")
        if not text:
            ASCIIColors.error("provide text or --text-file")
            return 2
        kwargs: Dict[str, Any] = {}
        if args.voice:
            kwargs["voice"] = args.voice
        if args.language:
            kwargs["language"] = args.language
        if args.instruct:
            kwargs["instruct"] = args.instruct
        if args.task:
            kwargs["task"] = args.task
        if args.reference_audio:
            kwargs["reference_audio"] = args.reference_audio
        if args.reference_text:
            kwargs["reference_text"] = args.reference_text
        data = binding.generate_audio(text, **kwargs)
        Path(args.out).write_bytes(data)
        ASCIIColors.success(f"wrote {len(data)} bytes to {args.out}")
        return 0

    if args.command == "zoo":
        entries = binding.get_zoo()
        if args.json:
            print(json.dumps(entries, indent=2))
            return 0
        for entry in entries:
            print(f"{entry['name']:<28s} {entry['size']:>10s}  {entry['description']}")
        return 0

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # pragma: no cover - top-level safety net
        ASCIIColors.error(f"Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
