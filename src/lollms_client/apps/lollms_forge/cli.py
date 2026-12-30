
#!/usr/bin/env python3
"""lollms_forge — Build LoLLMs connectors for any app.

The LoLLMs-native take on "CLI-Anything": analyze any local application or API,
generate a portable LCP toolset from it, keep the credentials referenced (never
embedded), and self-test the result. A generated connector is a plain handbag
toolset — the agent can drive any software without shipping a whole MCP server.

Usage:
    lollms-forge analyze <target|openapi.json>
    lollms-forge generate <spec.json> -o <handbag-dir> [--yes]
    lollms-forge validate <handbag-dir>
    lollms-forge list <dir>

The drone can run completely offline (``--spec-only``) or borrow the LoLLMs
mesh for the analysis step when a client is configured.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from ascii_colors import ASCIIColors

from lollms_client.apps.lollms_forge import APP_NAME, APP_VERSION
from lollms_client.apps.lollms_forge.analyzer import make_spec
from lollms_client.apps.lollms_forge.generator import generate_toolset


def _cmd_analyze(args: argparse.Namespace) -> int:
    """Analyze a target (CLI or OpenAPI schema) and write a forge spec."""
    spec = make_spec(args.target, kind=args.kind, timeout=args.timeout)
    out_path = Path(args.output).expanduser() if args.output else None
    if out_path:
        out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        ASCIIColors.success(f"[lollms_forge] Spec written to {out_path}")
    else:
        print(json.dumps(spec, indent=2, ensure_ascii=False))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    """Generate a portable LCP toolset from a forge spec."""
    spec_path = Path(args.spec).expanduser()
    if not spec_path.exists():
        ASCIIColors.error(f"[lollms_forge] Spec not found: {spec_path}")
        return 1
    spec = json.loads(spec_path.read_text(encoding="utf-8", errors="replace"))
    result = generate_toolset(spec, args.output, yes=args.yes)
    if not result.get("ok"):
        ASCIIColors.error(f"[lollms_forge] {result.get('error')}")
        return 1
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Self-test a generated connector (import + callable introspection)."""
    d = Path(args.dir).expanduser()
    tools_py = d / "TOOLS.py"
    desc = d / "description.yaml"
    if not tools_py.exists():
        ASCIIColors.error(f"[lollms_forge] No generated TOOLS.py in {d}")
        return 1

    try:
        mod = _load_generated_module(tools_py)
    except Exception as exc:  # noqa: BLE001
        ASCIIColors.error(f"[lollms_forge] Failed to import TOOLS.py: {exc}")
        return 1

    callables = sorted(
        n for n, v in vars(mod).items() if n.startswith("tool_") and callable(v)
    )
    if not callables:
        ASCIIColors.warning("[lollms_forge] No tool_* callables found in TOOLS.py.")
        return 1
    ASCIIColors.success(
        f"[lollms_forge] {d.name}: {len(callables)} tool(s): {', '.join(callables)}"
    )

    if desc.exists():
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(desc.read_text(encoding="utf-8", errors="replace")) or {}
            declares = [c.get("name") for c in (data.get("commands") or []) if isinstance(c, dict)]
            missing = [c for c in declares if c not in callables]
            if missing:
                ASCIIColors.warning(
                    f"[lollms_forge] description.yaml declares unrecognised tools: {missing}"
                )
        except Exception as exc:  # noqa: BLE001
            ASCIIColors.warning(f"[lollms_forge] Could not read description.yaml: {exc}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """List generated connectors under a directory (one dir per connector)."""
    root = Path(args.dir).expanduser()
    if not root.exists():
        ASCIIColors.error(f"[lollms_forge] Directory not found: {root}")
        return 1
    found = [p for p in sorted(root.rglob("TOOLS.py"))]
    for p in found:
        print(p.parent)
    if not found:
        ASCIIColors.info("[lollms_forge] No generated connectors found.")
    return 0


def _load_generated_module(path: Path) -> Any:
    """Import a generated TOOLS.py module by file path (unique module name)."""
    name = f"lollms_forge_generated_{abs(hash(str(path.resolve()))) % 1_000_000}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build an import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser."""
    parser = argparse.ArgumentParser(
        prog="lollms-forge",
        description=(
            "Build LoLLMs connectors for any app. Analyze a local CLI or OpenAPI "
            "schema, generate a portable LCP toolset, and self-test it."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze a target and produce a forge spec")
    p_an.add_argument("target", help="Executable name/path, or an OpenAPI .json/.yaml file")
    p_an.add_argument("--kind", choices=["auto", "cli", "openapi"], default="auto")
    p_an.add_argument("--timeout", type=int, default=8, help="Probe timeout (seconds)")
    p_an.add_argument("-o", "--output", help="Write spec JSON here (default: stdout)")
    p_an.set_defaults(func=_cmd_analyze)

    p_gen = sub.add_parser("generate", help="Generate a portable LCP toolset from a spec")
    p_gen.add_argument("spec", help="Path to a forge spec JSON")
    p_gen.add_argument("-o", "--output", required=True, help="Output handbag/toolset directory")
    p_gen.add_argument("--yes", action="store_true", help="Overwrite an existing connector without asking")
    p_gen.add_argument("--quiet", action="store_true", help="Suppress the JSON summary")
    p_gen.set_defaults(func=_cmd_generate)

    p_val = sub.add_parser("validate", help="Self-test a generated connector")
    p_val.add_argument("dir", help="Generated connector directory (contains TOOLS.py)")
    p_val.set_defaults(func=_cmd_validate)

    p_ls = sub.add_parser("list", help="List generated connectors under a directory")
    p_ls.add_argument("dir", nargs="?", default=".", help="Root directory to scan")
    p_ls.set_defaults(func=_cmd_list)

    return parser


def main(argv: Optional[list] = None) -> int:
    """Entry point for the ``lollms-forge`` command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        ASCIIColors.warning("[lollms_forge] Interrupted.")
        return 130
    except Exception as exc:  # noqa: BLE001
        ASCIIColors.error(f"[lollms_forge] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
