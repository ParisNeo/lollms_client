
"""Command-line interface for the acestep_cpp TTM binding.

Run as a module (from the lollms_client source tree)::

    python -m lollms_client.ttm_bindings.acestep_cpp check
    python -m lollms_client.ttm_bindings.acestep_cpp install-deps
    python -m lollms_client.ttm_bindings.acestep_cpp download-weights --variant turbo
    python -m lollms_client.ttm_bindings.acestep_cpp install-engine --binary-url URL
    python -m lollms_client.ttm_bindings.acestep_cpp setup --variant turbo
    python -m lollms_client.ttm_bindings.acestep_cpp list-variants

Shared options on every subcommand::

    --engine-dir <path>   Override where ace-lm / ace-synth live.
    --models-dir <path>   Override where the GGUF weights live.
    -v / --verbose        Emit the binding's stderr trace.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from ascii_colors import ASCIIColors

from . import AcestepCppTTMBinding


# ── Pretty printing ──────────────────────────────────────────────────────────

def _print_ready(report: Dict[str, Any]) -> None:
    ok = bool(report.get("ready"))
    colour = ASCIIColors.green if ok else ASCIIColors.red
    colour(f"Ready: {'YES' if ok else 'NO'}")
    print(f"  engine: {report['engine']['dir']}")
    print(f"    ace-lm     : {'OK' if report['engine']['ace_lm'] else 'MISSING'}")
    print(f"    ace-synth  : {'OK' if report['engine']['ace_synth'] else 'MISSING'}")

    models = report["models"]
    print(f"  models: {models['dir']}")
    for role, key in (
        ("DiT weights",   "dit_files"),
        ("LM weights",    "lm_files"),
        ("text encoder",  "text_encoder_files"),
        ("vocoder / VAE", "vae_files"),
    ):
        files = models.get(key) or []
        print(f"    {role:14s} ({len(files)}):")
        for name in files:
            print(f"      - {name}")

    print("  python deps:")
    for name, present in report["python_deps"].items():
        print(f"    {name:16s} : {'OK' if present else 'MISSING'}")

    if report["missing"]:
        # ``ASCIIColors.yellow`` renders + emits; use print() so the heading
        # is emitted once, not twice.
        print("\nMissing components:")
        for item in report["missing"]:
            print(f"  - {item}")


def _print_result(result: Dict[str, Any]) -> int:
    ok = bool(result.get("status"))
    printer = ASCIIColors.success if ok else ASCIIColors.error
    printer(result.get("message", "(no message)"))
    for key in ("engine_dir", "models_dir", "variant", "installed", "downloaded"):
        if key in result:
            value = result[key]
            if isinstance(value, (list, tuple)):
                value = list(value)
            print(f"  {key} = {value}")
    if "build_hint" in result:
        print()
        print(ASCIIColors.info("Build recipe:"))
        print(result["build_hint"])
    return 0 if ok else 1


def _progress_printer(message: Dict[str, Any]) -> None:
    stage = message.get("stage", "?")
    text = message.get("message", "")
    print(f"[{stage}] {text}")


# ── Argument parsing ─────────────────────────────────────────────────────────

def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine-dir", default=None,
                        help="Folder containing the ace-lm / ace-synth binaries.")
    parser.add_argument("--models-dir", default=None,
                        help="Folder containing the GGUF weights.")
    parser.add_argument("--device", default="",
                        help="Execution device (CUDA0 / Vulkan0 / CPU / empty=auto).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Emit [AcestepC++] trace lines on stderr.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lollms_client.ttm_bindings.acestep_cpp",
        description="Install and prepare the acestep.cpp local music engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Report what is installed and what is missing.")
    _common_options(check)

    deps = sub.add_parser("install-deps", help="Install huggingface_hub via pipmaster/pip.")
    _common_options(deps)

    weights = sub.add_parser("download-weights",
                             help="Download the DiT + LM GGUF for a variant.")
    _common_options(weights)
    weights.add_argument("--variant", default="turbo",
                         help="Model variant (turbo / sft / base / xl-turbo / ...).")
    weights.add_argument("--force", action="store_true",
                         help="Re-download even if the file already exists.")

    engine = sub.add_parser("install-engine",
                            help="Install ace-lm / ace-synth into engine_dir.")
    _common_options(engine)
    engine.add_argument("--binary-url", default=None,
                        help="Direct URL to a prebuilt archive (zip).")
    engine.add_argument("--force", action="store_true",
                        help="Re-install even if the engine is already present.")

    setup = sub.add_parser("setup",
                           help="One-shot: dependencies + engine + weights.")
    _common_options(setup)
    setup.add_argument("--variant", default="turbo",
                       help="Model variant to download.")
    setup.add_argument("--binary-url", default=None,
                       help="Direct URL to a prebuilt engine archive (zip).")

    zoo = sub.add_parser("list-variants",
                         help="Print every downloadable weight variant.")
    _common_options(zoo)
    zoo.add_argument("--json", action="store_true",
                     help="Emit the raw JSON list (for scripting).")

    sub.add_parser("commands",
                   help="Print every install/download command as JSON.")
    return parser


# ── Dispatch ─────────────────────────────────────────────────────────────────

def _make_binding(args: argparse.Namespace) -> AcestepCppTTMBinding:
    return AcestepCppTTMBinding(
        engine_dir=args.engine_dir,
        models_dir=args.models_dir,
        device=getattr(args, "device", "") or "",
        debug=getattr(args, "verbose", False),
    )


def _run(args: argparse.Namespace) -> int:  # noqa: PLR0911 - dispatch table
    if args.command == "commands":
        commands: List[Dict[str, Any]] = AcestepCppTTMBinding().commands()
        print(json.dumps(commands, indent=2))
        return 0

    binding = _make_binding(args)

    if args.command == "check":
        report = binding.check_installation()
        _print_ready(report)
        return 0 if report["ready"] else 1

    if args.command == "install-deps":
        return _print_result(
            binding.install_python_dependencies(
                progress_callback=_progress_printer
            )
        )

    if args.command == "download-weights":
        return _print_result(
            binding.download_weights(
                args.variant,
                force=args.force,
                progress_callback=_progress_printer,
            )
        )

    if args.command == "install-engine":
        return _print_result(
            binding.install_engine(
                binary_url=args.binary_url,
                force=args.force,
                progress_callback=_progress_printer,
            )
        )

    if args.command == "setup":
        result = binding.setup(
            args.variant,
            binary_url=args.binary_url,
            progress_callback=_progress_printer,
        )
        _print_result(result)
        if "ready" in result:
            print()
            _print_ready(result["ready"])
        return 0 if result.get("status") else 1

    if args.command == "list-variants":
        zoo = binding.get_zoo()
        if args.json:
            print(json.dumps(zoo, indent=2))
            return 0
        for entry in zoo:
            print(f"{entry['name']:<18s} {entry['size']:>10s}  {entry['description']}")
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
