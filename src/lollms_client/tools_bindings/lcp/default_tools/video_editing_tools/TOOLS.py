"""Video editing toolset (text-guided edits on an existing clip).

Library slug: ``video_editing_tools``. Opt-in via
``from_handbag(..., expose_builtin_tools=["video_editing_tools"])``.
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


def tool_edit_video(
    instruction: str,
    video_path: str = "",
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Edit an existing video per a text instruction.

    Args:
        instruction: Text instruction describing the desired edit.
        video_path: Path to the source video (relative to workspace, or absolute).
    Returns:
        dict with keys: success, output (saved video path), error (when success is False).
    """
    ttv = _resolve_ttv(env=env, client=lollms_client_instance)
    if ttv is None:
        return {"success": False, "error": "No TTV binding configured — video editing requires TTV."}
    if not video_path:
        return {"success": False, "error": "video_path is required."}
    src = Path(video_path)
    if not src.is_file():
        return {"success": False, "error": f"Source video not found: {video_path}"}
    try:
        edit_call = getattr(ttv, "edit_video", None)
        if edit_call is None:
            return {"success": False, "error": "TTV binding does not expose edit_video."}
        result = edit_call(video_path=str(src), prompt=instruction)
        video_data = getattr(result, "video", None) or getattr(result, "video_data", None) or result
        workspace = Path(getattr(env, "workspace_path", src.parent)) if env else src.parent
        out_path = workspace / f"edited_video_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4"
        if isinstance(video_data, (bytes, bytearray)):
            out_path.write_bytes(bytes(video_data))
            return {"success": True, "output": str(out_path)}
        return {"success": True, "output": str(video_data)[:200]}
    except Exception as exc:
        return {"success": False, "error": f"Video edit failed: {exc}"}