"""Image editing toolset (text-guided edits on an existing image).

Library slug: ``image_editing_tools``. Opt-in via
``from_handbag(..., expose_builtin_tools=["image_editing_tools"])``.
Replaces ``chat(enable_image_editing=True)``.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_tti(env: Optional[Any] = None, client: Optional[Any] = None) -> Optional[Any]:
    if env is not None and getattr(env, "tti", None) is not None:
        return env.tti
    if client is not None:
        tti = getattr(client, "tti", None)
        if tti is not None:
            return tti
    return None


def tool_edit_image(
    instruction: str,
    image_path: str = "",
    description: str = "",
    env: Any = None,
    lollms_client_instance: Any = None,
) -> Dict[str, Any]:
    """Edit an existing image according to a text instruction.

    Args:
        instruction: Text instruction describing the desired edit.
        image_path: Path to the source image (relative to the workspace, or absolute).
        description: Free-text note stored alongside the artefact.
    Returns:
        dict with keys: success, output (saved path), error (when success is False).
    """
    tti = _resolve_tti(env=env, client=lollms_client_instance)
    if tti is None:
        return {"success": False, "error": "No TTI binding configured — image editing requires TTI."}
    if not image_path:
        return {"success": False, "error": "image_path is required."}
    src = Path(image_path)
    if not src.is_file():
        return {"success": False, "error": f"Source image not found: {image_path}"}
    try:
        edit_call = getattr(tti, "edit_image", None)
        if edit_call is None:
            return {"success": False, "error": "TTI binding does not expose edit_image."}
        result = edit_call(image_path=str(src), prompt=instruction)
        image_data = getattr(result, "image", None) or getattr(result, "image_data", None) or result
        workspace = Path(getattr(env, "workspace_path", src.parent)) if env else src.parent
        out_name = f"edited_{src.stem}_new.png"
        out_path = workspace / out_name
        try:
            if isinstance(image_data, (bytes, bytearray)):
                out_path.write_bytes(bytes(image_data))
            elif isinstance(image_data, str) and image_data.startswith("data:"):
                _, b64 = image_data.split(",", 1)
                out_path.write_bytes(base64.b64decode(b64))
            else:
                return {"success": True, "output": str(image_data)[:200]}
            return {"success": True, "output": str(out_path), "description": description}
        except Exception as exc:
            return {"success": False, "error": f"Persist failed: {exc}"}
    except Exception as exc:
        return {"success": False, "error": f"Image edit failed: {exc}"}