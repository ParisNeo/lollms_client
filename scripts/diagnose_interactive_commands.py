
"""Diagnostic: is the interactive-command feature fully deployed?

Run this on the machine that serves the lollms admin UI (with the SAME Python
interpreter as the running backend) to find out which layer is stale when a
command like "Bind Vision Projector" shows no dropdown.

    python scripts/diagnose_interactive_commands.py

It prints a checklist: each item is OK or MISSING with the exact fix.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path


def _ok(label: str, detail: str = "") -> None:
    print(f"  [OK]      {label}" + (f"  ({detail})" if detail else ""))


def _bad(label: str, fix: str) -> None:
    print(f"  [MISSING] {label}")
    print(f"            FIX: {fix}")


def check_lollms_client() -> bool:
    print("\n1) lollms_client — binding interactive support")
    all_ok = True
    try:
        import lollms_client
        ver = getattr(lollms_client, "__version__", "?")
        _ok("importable", f"version {ver}")
    except Exception as e:  # pragma: no cover - diagnostic
        _bad("import lollms_client", f"{e}")
        return False

    try:
        from lollms_client.llm_bindings.llama_cpp_server import LlamaCppServerBinding

        sig = inspect.signature(LlamaCppServerBinding.bind_multimodal_model)
        if "request_input" in sig.parameters:
            _ok("bind_multimodal_model declares request_input")
        else:
            all_ok = False
            _bad(
                "bind_multimodal_model has NO request_input parameter",
                "cd ~/lollms_client && git pull && pip install -e .  (then restart lollms)",
            )

        up = inspect.signature(LlamaCppServerBinding.update)
        if "request_input" in up.parameters:
            _ok("update declares request_input")
        else:
            all_ok = False
            _bad(
                "update has NO request_input parameter",
                "cd ~/lollms_client && git pull && pip install -e .",
            )

        mod_file = inspect.getsourcefile(LlamaCppServerBinding)
        _ok("binding module path", mod_file or "?")
    except Exception as e:  # pragma: no cover
        all_ok = False
        _bad("inspect LlamaCppServerBinding", f"{e}")
    return all_ok


def check_backend() -> bool:
    print("\n2) Backend (simplified_lollms) — dispatch + answer endpoint")
    all_ok = True
    try:
        import backend.task_manager as tm

        has_req = hasattr(tm.Task, "request_input")
        has_res = hasattr(tm, "resolve_input")
        if has_req and has_res:
            _ok("Task.request_input + resolve_input present")
        else:
            all_ok = False
            _bad(
                "task_manager lacks request_input/resolve_input",
                "cd ~/simplified_lollms && git pull  (then restart lollms)",
            )
        _ok("task_manager path", tm.__file__)
    except Exception as e:  # pragma: no cover
        all_ok = False
        _bad("import backend.task_manager", f"{e}")
        return all_ok

    try:
        import backend.routers.tasks as tr

        routes = [getattr(r, "path", "") for r in getattr(tr.tasks_router, "routes", [])]
        if any("/input" in p for p in routes):
            _ok("POST /api/tasks/{task_id}/input route registered")
        else:
            all_ok = False
            _bad(
                "tasks router has no /input route",
                "cd ~/simplified_lollms && git pull && restart lollms",
            )
    except Exception as e:  # pragma: no cover
        all_ok = False
        _bad("import backend.routers.tasks", f"{e}")
    return all_ok


def check_frontend_bundle() -> bool:
    print("\n3) Frontend bundle — interactive form + WS 'task_input' handling")
    # Heuristic: locate the built SPA assets and grep for markers.
    candidates = []
    for base in [Path.cwd(), Path.cwd() / "frontend", Path("/opt/lollms")]:
        for pat in ("**/assets/*.js", "**/dist/**/*.js", "**/static/**/*.js"):
            try:
                candidates.extend(base.glob(pat))
            except Exception:
                pass
    seen = {"form": False, "ws": False}
    for f in candidates:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "Input required" in text or "commandPendingInput" in text or "submitTaskInput" in text:
            seen["form"] = True
        if "task_input" in text:
            seen["ws"] = True
        if seen["form"] and seen["ws"]:
            break

    all_ok = True
    if seen["form"]:
        _ok("built SPA contains the interactive form marker")
    else:
        all_ok = False
        _bad(
            "built SPA does NOT contain the interactive form",
            "cd ~/simplified_lollms/frontend/webui && npm run build  (then hard-refresh the browser)",
        )
    if seen["ws"]:
        _ok("built SPA handles the 'task_input' WS event")
    else:
        all_ok = False
        _bad(
            "built SPA does NOT handle 'task_input'",
            "cd ~/simplified_lollms/frontend/webui && npm run build",
        )
    return all_ok


def main() -> int:
    print("=== Interactive binding commands — deployment diagnostic ===")
    c1 = check_lollms_client()
    c2 = check_backend()
    c3 = check_frontend_bundle()
    print("\n=== SUMMARY ===")
    print(json.dumps(
        {"lollms_client": c1, "backend": c2, "frontend_bundle": c3},
        indent=2,
    ))
    if c1 and c2 and c3:
        print("\nAll layers look up-to-date. If the form still doesn't appear, open the")
        print("browser devtools console and confirm a WebSocket message of type")
        print("'task_input' arrives when you click Execute.")
        return 0
    print("\nAt least one layer is stale — apply the FIX lines above, then retry.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
