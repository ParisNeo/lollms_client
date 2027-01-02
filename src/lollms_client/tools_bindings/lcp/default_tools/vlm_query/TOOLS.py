
import base64
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

TOOL_LIBRARY_NAME = "VLM Vision Query"
TOOL_LIBRARY_DESC = "Inspect, analyze, and query local workspace images using the active Vision-Language Model (VLM)."
TOOL_LIBRARY_ICON = "\U0001f52e\U0001f48e"


def init_tools_library() -> None:
    pass


def _vlm_result_to_text(res: Any) -> Tuple[bool, str]:
    """Normalizes a VLM binding reply into ``(ok, text_or_error)``.

    Vision bindings signal failures by returning an OpenAI-style error
    envelope (``{"status": "error", "message": "..."}``) rather than
    raising. Treating that envelope as a "description" makes the calling
    model believe the image WAS analysed when it was not — so we surface
    it as an actionable failure instead.
    """
    if isinstance(res, dict):
        status = str(res.get("status", "")).strip().lower()
        err = res.get("error") or res.get("message")
        if status in ("error", "failed", "failure") or (err and status in ("", "error")):
            detail = str(err or res).strip() or "unknown error"
            return False, (
                "The vision-capable model accepted the image request but the "
                f"backend rejected it: {detail}. This is a server/model-side "
                "rejection (e.g. the deployed model cannot take image inputs), "
                "NOT a missing vision capability on the client."
            )
        text = res.get("output") or res.get("text") or res.get("content")
        if isinstance(text, str):
            return True, text.strip()
    if res is None:
        return False, "The vision model returned no output."
    return True, str(res).strip()


def _model_name_suggests_vision(name: str) -> bool:
    """True when a model name looks like a vision model (…-vl / vision / pixtral)."""
    n = (name or "").lower()
    return any(tok in n for tok in ("-vl", "_vl", "vision", "pixtral", "llava", "minicpm-v", "-v-", "gemma3"))


def _select_vlm(client: Any) -> Optional[Any]:
    """Resolves the best vision-capable binding for a VLM query.

    Precedence:
      1. The **active** ``client.llm`` *when the live model is actually vision
         capable* — checked on the live model (``vision_enabled`` + name
         heuristic), NOT via the binding-level ``has_vision_capability()``.
         A binding can advertise vision while the loaded profile points at a
         text-only model (e.g. Qwen3-35B-A3B on the ``lollms`` binding) — in
         that case the backend rejects the image with a 400.
      2. A vision-capable SmartRouter child binding.
      3. Any mounted/declared vision binding via ``find_available_vlm``.
      4. The binding-level probe as a last resort (legacy/mocks).
    """
    active_llm = getattr(client, "llm", None)

    def _live_vision(obj: Any) -> bool:
        if obj is None:
            return False
        if getattr(obj, "vision_enabled", False):
            return True
        model_name = getattr(obj, "model_name", "") or getattr(obj, "model", "")
        return _model_name_suggests_vision(str(model_name))

    if _live_vision(active_llm):
        return active_llm
    if active_llm is not None and isinstance(getattr(active_llm, "child_bindings", None), dict):
        for child in active_llm.child_bindings.values():
            if _live_vision(child):
                return child
    if hasattr(client, "find_available_vlm") and not hasattr(client, "_mock_return_value"):
        try:
            vlm = client.find_available_vlm()
            if vlm:
                return vlm
        except Exception:
            pass
    # Last resort: the binding-level probe. Do NOT trust it when the live model
    # explicitly declares itself non-vision (that is exactly the "binding
    # advertises vision, loaded profile is text-only → 400" case).
    explicitly_text_only = (
        active_llm is not None
        and hasattr(active_llm, "vision_enabled")
        and not bool(getattr(active_llm, "vision_enabled"))
        and not _model_name_suggests_vision(
            str(getattr(active_llm, "model_name", "") or getattr(active_llm, "model", ""))
        )
    )
    if (
        active_llm is not None
        and not explicitly_text_only
        and hasattr(client, "has_vision_capability")
        and not hasattr(client, "_mock_return_value")
    ):
        try:
            if client.has_vision_capability():
                return active_llm
        except Exception:
            pass
    return None


def tool_inspect_image(
    image_path: str,
    query: str = "Describe this image in detail, identify its visual subject, text, and categorize it.",
    env: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Visually inspects and analyzes a local image file from the workspace using the active Vision-Language Model (VLM).
    Use this tool to categorize ambiguous images, identify subjects (portraits, AI art, screenshots, diagrams), or read text inside images.

    Args:
        image_path (str): Relative or absolute path to the image file in the workspace (e.g. 'photo.jpg', 'media/image.png').
        query (str, optional): The visual question to ask about the image. Defaults to description and categorization.
    """
    client = env.client if env else None
    if not client:
        return {"success": False, "error": "LollmsClient instance not available (env.client)."}

    p = Path(image_path)
    if not p.exists():
        ws_root = getattr(env, "workspace_path", None) or Path.cwd()
        p = Path(ws_root) / image_path

    if not p.exists() or not p.is_file():
        return {"success": False, "error": f"Image file not found: '{image_path}'."}

    try:
        raw_bytes = p.read_bytes()
        ext = p.suffix.lower().lstrip(".") or "png"
        b64_data = base64.b64encode(raw_bytes).decode("utf-8")
        data_uri = f"data:image/{ext};base64,{b64_data}"
    except Exception as ex:
        return {"success": False, "error": f"Failed to read image file '{image_path}': {ex}"}

    vlm = _select_vlm(client)
    if not vlm:
        return {"success": False, "error": "No Vision-Language Model (VLM) is mounted."}

    try:
        messages = [
            {"role": "system", "content": "You are an expert visual analysis assistant. Answer concisely and accurately."},
            {"role": "user", "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": data_uri}}
            ]}
        ]

        if hasattr(vlm, "generate_from_messages"):
            res = vlm.generate_from_messages(messages=messages, temperature=0.1, n_predict=512)
        elif hasattr(vlm, "generate_text"):
            res = vlm.generate_text(prompt=query, images=[b64_data], temperature=0.1, n_predict=512)
        else:
            return {"success": False, "error": "VLM binding does not support visual generation."}

        ok, desc_text = _vlm_result_to_text(res)
        if not ok:
            return {"success": False, "error": desc_text}
        return {
            "success": True,
            "image_path": str(image_path),
            "output": desc_text,
            "prompt_injection": f"\n\n\U0001f52e\U0001f48e **Visual Inspection (`{p.name}`):**\n{desc_text}\n"
        }
    except Exception as ex:
        return {"success": False, "error": f"Visual inspection failed: {ex}"}


def tool_look_at_image(
    image_path: str,
    question: str = "",
    env: Optional[Any] = None
) -> Dict[str, Any]:
    """Attach an image file's pixels to the agent's next context, so the model can look at it.

    This is the canonical "look at image" tool. Unlike ``tool_inspect_image``
    (which delegates to a separate VLM and returns a text description), this
    tool returns the image itself as a base64 payload in its result. The chat
    loop's generic image collector (``inject_tool_images_for_vlm``) walks the
    result dict and injects the picture as an actual image block on the agent's
    current user message — so a vision-capable model sees the real pixels on
    the very next round.

    When the active model is NOT vision-capable, the tool falls back to a VLM
    query and returns that text description so the model still learns what the
    image shows.

    Args:
        image_path (str): Workspace-relative or absolute path to an image file.
        question (str, optional): Optional question to answer about the image.
            Only used for the non-vision VLM fallback (when present).
    """
    client = env.client if env else None
    if not client:
        return {"success": False, "error": "LollmsClient instance not available (env.client)."}

    p = Path(image_path)
    if not p.exists():
        ws_root = getattr(env, "workspace_path", None) or Path.cwd()
        p = Path(ws_root) / image_path
    if not p.exists() or not p.is_file():
        return {"success": False, "error": f"Image file not found: '{image_path}'."}

    try:
        raw_bytes = p.read_bytes()
        ext = p.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        b64_data = base64.b64encode(raw_bytes).decode("utf-8")
    except Exception as ex:
        return {"success": False, "error": f"Failed to read image file '{image_path}': {ex}"}

    # If the active model has no native vision, fall back to the VLM query tool.
    vision_ok = False
    if hasattr(client, "has_vision_capability") and not hasattr(client, "_mock_return_value"):
        try:
            vision_ok = bool(client.has_vision_capability())
        except Exception:
            vision_ok = False
    else:
        active_llm = getattr(client, "llm", None)
        vision_ok = bool(getattr(active_llm, "vision_enabled", False))

    if not vision_ok:
        fallback_q = question or "Describe this image in detail, identify its visual subject, text, and categorize it."
        res = tool_inspect_image(image_path=str(p), query=fallback_q, env=env)
        if res.get("success"):
            res["attached_via"] = "vlm_text_fallback"
        return res

    # Vision-capable: hand the image payload back. The generic collector
    # (inject_tool_images_for_vlm) discovers the base64 payload by walking the
    # result dict (``image_b64`` and ``images`` entries are both detected) and
    # injects it as an actual image block on the agent's current user message.
    prompt_note = question.strip() if question.strip() else f"Look at the attached image '{p.name}' and describe what you see."
    return {
        "success": True,
        "image_path": str(p),
        "image_b64": b64_data,
        "images": [b64_data],
        "image_media_types": [mime],
        "output": f"Image '{p.name}' attached: examine it directly in your next step.",
        "prompt_injection": f"\n\n[LOOK_AT_IMAGE] The image '{p.name}' is attached to your current user message as a real image. Look at it directly to answer: {prompt_note}\n",
    }


def tool_vlm_query(

    query: str,
    image_path: Optional[str] = None,
    image_index: int = -1,
    env: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Queries the Vision-Language Model (VLM) about an image file on disk or an image from the conversation.

    Args:
        query (str): The specific question to ask the VLM about the image.
        image_path (str, optional): Path to the image file in the workspace.
        image_index (int, optional): 0-based index of the image in the last user message if querying chat images.
    """
    if image_path:
        return tool_inspect_image(
            image_path=image_path,
            query=query,
            env=env
        )

    discussion_instance = env.discussion if env else None
    client = env.client if env else None
    if not discussion_instance or not client:
        return {"success": False, "error": "System context not available (env.discussion / env.client)."}

    vlm = _select_vlm(client)
    if not vlm:
        return {"success": False, "error": "No Vision-Language Model (VLM) is mounted."}

    try:
        branch = discussion_instance.get_branch(discussion_instance.active_branch_id) if hasattr(discussion_instance, "get_branch") else None
        if not branch:
            return {"success": False, "error": "No conversation history found."}

        user_msgs = [m for m in branch if getattr(m, "sender_type", "") == "user"]
        if not user_msgs:
            return {"success": False, "error": "No user message with images found."}

        images = getattr(user_msgs[-1], "images", []) or []
        if image_index < 0 or image_index >= len(images):
            return {"success": False, "error": f"Invalid image_index. Contains {len(images)} image(s)."}

        target_b64 = images[image_index]
        if target_b64.startswith("data:image"):
            target_b64 = target_b64.split(";base64,")[1]

        data_uri = f"data:image/jpeg;base64,{target_b64}"
        messages = [
            {"role": "system", "content": "You are a vision analysis assistant. Answer concisely."},
            {"role": "user", "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": data_uri}}
            ]}
        ]
        res = vlm.generate_from_messages(messages=messages, temperature=0.1, n_predict=512)
        ok, text = _vlm_result_to_text(res)
        if not ok:
            return {"success": False, "error": text}
        return {"success": True, "output": text}
    except Exception as e:
        return {"success": False, "error": f"VLM query failed: {e}"}
