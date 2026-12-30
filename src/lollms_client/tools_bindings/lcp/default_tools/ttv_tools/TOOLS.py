"""Text-to-video toolset.

Library slug: ``ttv_tools``. Replaces ``chat(enable_ttv=True)``. Opt-in via
``from_handbag(..., expose_builtin_tools=["ttv_tools"])``.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_ttv(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "ttv", None) is not None:
        return env.ttv
    if client is not None:
        return getattr(client, "ttv", None)
    return None


def tool_generate_video(
    prompt: str,
    duration_seconds: int = 4,
    timeout: Optional[int] = None,
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Generate a short video from a text prompt using the active TTV binding.

    Args:
        prompt: Description of the desired video.
        duration_seconds: Target duration (binding-capped).
        timeout: Optional per-request read timeout in seconds for the render.
            Heavy renders (long prompts, high step counts, long durations) can
            exceed the binding default; pass a larger value (or 0 for no cap)
            when the backend needs more time.
    Returns:
        dict with keys: success, output (saved video path), error (when success is False).
    """
    ttv = _resolve_ttv(env=env, client=lollms_client_instance)
    if ttv is None:
        return {"success": False, "error": "No TTV binding configured."}
    try:
        call_kwargs: Dict[str, Any] = {"prompt": prompt, "duration": duration_seconds}
        if timeout is not None:
            call_kwargs["timeout"] = timeout
        result = ttv.generate_video(**call_kwargs)
        video_data = getattr(result, "video", None) or getattr(result, "video_data", None) or result
        workspace = Path(getattr(env, "workspace_path", ".")) if env else Path(".")
        workspace.mkdir(parents=True, exist_ok=True)
        out_path = workspace / f"video_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4"
        if isinstance(video_data, (bytes, bytearray)):
            out_path.write_bytes(bytes(video_data))
            return {"success": True, "output": str(out_path)}
        return {"success": True, "output": str(video_data)[:200]}
    except Exception as exc:
        return {"success": False, "error": f"TTV failed: {exc}"}