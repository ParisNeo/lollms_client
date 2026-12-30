
"""Analyze a target application so its capabilities can be exposed as LCP tools.

The analyzer produces a *forge spec*: a plain JSON dict describing what the
target can do. Everything in it is derived from the target itself — never from
credentials — so the spec is safe to keep in version control.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


#: Hard ceiling on a probe subprocess output (chars) — an app that prints a
#: giant help screen must not blow up the spec.
MAX_PROBE_CHARS = 20_000


def _run_probe(cmd: List[str], timeout: int = 8) -> Dict[str, Any]:
    """Run a probe command, returning {ok, stdout, stderr, returncode}."""
    if shutil.which(cmd[0]) is None and not Path(cmd[0]).exists():
        return {"ok": False, "stdout": "", "stderr": f"command not found: {cmd[0]}", "returncode": 127}
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return {
            "ok": out.returncode == 0,
            "stdout": (out.stdout or "")[:MAX_PROBE_CHARS],
            "stderr": (out.stderr or "")[:MAX_PROBE_CHARS],
            "returncode": out.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"probe timed out after {timeout}s", "returncode": -1}
    except Exception as exc:  # noqa: BLE001 — probe must never raise
        return {"ok": False, "stdout": "", "stderr": str(exc), "returncode": -1}


def _extract_subcommands(help_text: str) -> List[str]:
    """Extract subcommands from a typical argparse/click help screen.

    Best-effort: detects the standard ``{a,b,c}`` usage block and the
    ``commands:`` listing, returning sorted unique names.
    """
    import re

    found: List[str] = []
    for m in re.finditer(r"\{([A-Za-z0-9_\-,\s]+)\}", help_text):
        for part in m.group(1).split(","):
            name = part.strip()
            if name and "-" not in name[:1]:
                found.append(name)
    # A line like "    subcommand    description" under a "commands:" header
    in_commands = False
    for line in help_text.splitlines():
        low = line.strip().lower()
        if low.startswith("commands") and low.endswith(":") or low in ("subcommands:", "positional arguments:"):
            in_commands = True
            continue
        if in_commands:
            if not line.strip():
                in_commands = False
                continue
            parts = line.strip().split()
            if parts and parts[0] and not parts[0].startswith("-"):
                found.append(parts[0])
    return sorted({f for f in found if f and f not in ("{", "}")})


def analyze_cli(target: str, timeout: int = 8) -> Dict[str, Any]:
    """Analyze a CLI executable and produce its forge spec.

    Probes ``<target> --help`` (and ``<target> help`` as a fallback) to record
    the invocable surface. This is the ``--help``/man-page step of the
    CLI-Anything workflow.
    """
    target = (target or "").strip()
    if not target:
        raise ValueError("analyze_cli needs a target name or path.")
    probe = _run_probe([target, "--help"], timeout=timeout)
    if not probe["ok"]:
        probe_alt = _run_probe([target, "help"], timeout=timeout)
        if probe_alt["ok"]:
            probe = probe_alt
    help_text = probe["stdout"] or probe["stderr"]
    subcommands = _extract_subcommands(help_text) if probe["ok"] else []
    return {
        "schema": "lollms_forge_spec/v1",
        "kind": "cli",
        "target": target,
        "description": f"LCP connector for CLI application '{target}'.",
        "commands": [
            {
                "name": f"tool_{sub.replace('-', '_')}",
                "action": sub,
                "description": f"Runs '{target} {sub}'.",
            }
            for sub in subcommands
        ] or [
            {
                "name": "tool_run",
                "action": "",
                "description": f"Runs the '{target}' executable with free arguments.",
            }
        ],
        "help_excerpt": help_text[:2000],
    }


def analyze_openapi(spec: str) -> Dict[str, Any]:
    """Analyze an OpenAPI schema file and produce its forge spec.

    Reads a local ``openapi.json`` (or ``openapi.yaml`` when ``yaml`` is
    installed) and exposes one tool per operation.
    """
    p = Path(spec).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"OpenAPI schema not found: {p}")
    raw = p.read_text(encoding="utf-8", errors="replace")
    data: Dict[str, Any]
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(raw) or {}
        except Exception:
            raise ValueError("PyYAML is required to read a YAML OpenAPI schema.")
    else:
        data = json.loads(raw)

    commands: List[Dict[str, Any]] = []
    for path, methods in (data.get("paths") or {}).items():
        if not isinstance(methods, dict):
            continue
        for method, op in methods.items():
            if method.lower() not in ("get", "post", "put", "patch", "delete"):
                continue
            op_id = (op or {}).get("operationId") or f"{method}_{path}"
            slug = "".join(ch if ch.isalnum() else "_" for ch in str(op_id)).strip("_").lower()
            base_url = ""
            for server in data.get("servers") or []:
                if isinstance(server, dict) and server.get("url"):
                    base_url = server["url"]
                    break
            commands.append(
                {
                    "name": f"tool_{slug}",
                    "action": f"{method.upper()} {path}",
                    "description": str((op or {}).get("summary") or (op or {}).get("description") or "")[:300],
                    "method": method.upper(),
                    "path": path,
                    "base_url": base_url,
                }
            )
    return {
        "schema": "lollms_forge_spec/v1",
        "kind": "openapi",
        "target": str(p),
        "description": f"LCP connector for OpenAPI schema '{p.name}'.",
        "commands": commands,
    }


def make_spec(target: str, *, kind: str = "auto", timeout: int = 8) -> Dict[str, Any]:
    """Analyze *target* as a CLI or an OpenAPI schema (auto-detected)."""
    if kind in ("auto", "openapi") and Path(str(target)).suffix.lower() in (".json", ".yaml", ".yml"):
        try:
            return analyze_openapi(str(target))
        except FileNotFoundError:
            if kind == "openapi":
                raise
    return analyze_cli(str(target), timeout=timeout)
