"""Text-to-music toolset.

Library slug: ``ttm_tools``. Replaces ``chat(enable_ttm=True)``. Opt-in via
``from_handbag(..., expose_builtin_tools=["ttm_tools"])``.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_ttm(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "ttm", None) is not None:
        return env.ttm
    if client is not None:
        return getattr(client, "ttm", None)
    return None


def tool_generate_music(
    prompt: str,
    duration_seconds: int = 30,
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Generate music from a text prompt using the active TTM binding.

    Args:
        prompt: Description of the desired music.
        duration_seconds: Target duration (binding-capped).
    Returns:
        dict with keys: success, output (saved audio path), error (when success is False).
    """
    ttm = _resolve_ttm(env=env, client=lollms_client_instance)
    if ttm is None:
        return {"success": False, "error": "No TTM binding configured."}
    try:
        result = ttm.generate_music(prompt=prompt, duration=duration_seconds)
        audio_data = getattr(result, "audio", None) or getattr(result, "audio_data", None) or result
        workspace = Path(getattr(env, "workspace_path", ".")) if env else Path(".")
        workspace.mkdir(parents=True, exist_ok=True)
        out_path = workspace / f"music_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        if isinstance(audio_data, (bytes, bytearray)):
            out_path.write_bytes(bytes(audio_data))
            return {"success": True, "output": str(out_path)}
        return {"success": True, "output": str(audio_data)[:200]}
    except Exception as exc:
        return {"success": False, "error": f"TTM failed: {exc}"}