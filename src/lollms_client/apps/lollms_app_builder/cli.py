
"""Command line entry point for lollms-app-builder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lollms_client import LollmsClient
from lollms_client.apps.lollms_app_builder.builder import AppBuilder


def build_client(binding: str, model: str, host: str, service_key: str) -> LollmsClient:
    binding_config: dict = {}
    if host:
        binding_config["host_address"] = host
    if service_key:
        binding_config["service_key"] = service_key
    return LollmsClient(
        llm_binding_profiles={
            "target": {"binding_name": binding, "binding_config": binding_config},
        },
        llm_model_profiles={
            "default": {
                "binding_profile_name": "target",
                "model_name": model,
                "is_default": True,
            },
        },
    )


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lollms-app-builder",
        description="Generate a lollms_client application from a skill library.",
    )
    parser.add_argument("--request", "-r", required=True, help="What the app should do.")
    parser.add_argument("--out", "-o", required=True, help="Folder to write the generated app into.")
    parser.add_argument("--skills", default="skills", help="Skill library folder (default: skills).")
    parser.add_argument("--binding", default="ollama", help="LLM binding name (default: ollama).")
    parser.add_argument("--model", default="llama3.1:8b", help="Model name.")
    parser.add_argument("--host", default="http://localhost:11434", help="Binding host address.")
    parser.add_argument("--service-key", default="", help="API key for a cloud binding.")
    parser.add_argument("--max-references", type=int, default=4, help="How many references to load.")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Generation token budget.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show which reference files would be selected; do not call the LLM.",
    )
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    skills_dir = Path(args.skills)

    if not skills_dir.is_dir():
        print(f"Skill directory not found: {skills_dir}", file=sys.stderr)
        return 2

    client: "LollmsClient | None" = None
    if not args.dry_run:
        try:
            client = build_client(args.binding, args.model, args.host, args.service_key)
        except Exception as exc:  # noqa: BLE001
            print(f"Client construction failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    try:
        builder = AppBuilder(
            client if client is not None else _NullClient(),
            skills_dir=skills_dir,
            max_references=args.max_references,
            max_tokens=args.max_tokens,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    result = builder.build(args.request, out_dir, dry_run=args.dry_run)
    print(result.summary())

    if args.dry_run:
        for ref in result.references_used:
            print(f"  - references/{ref}")
        return 0

    return 0 if result.ok else 1


class _NullClient:
    """Placeholder used in --dry-run so the builder can still be constructed."""

    def generate_text(self, *args, **kwargs):  # pragma: no cover - never called
        raise RuntimeError("No LLM client available in dry-run mode.")


if __name__ == "__main__":
    raise SystemExit(main())
