# llm_bindings/lollms/__init__.py
from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import re
import ssl
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import pipmaster as pm
pm.ensure_packages(["openai", "tiktoken"])

import httpx
import openai
import requests
import tiktoken
from ascii_colors import ASCIIColors, trace_exception

from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.lollms_types import ELF_COMPLETION_FORMAT, MSG_TYPE
from lollms_client.lollms_utilities import encode_image
from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.lollms_types import ELF_COMPLETION_FORMAT, MSG_TYPE
from lollms_client.lollms_utilities import encode_image
from lollms_client.llm_bindings._tool_loop import (
    MAX_TOOL_ROUNDS,
    accumulate_streamed_tool_deltas,
    build_assistant_tool_calls_message,
    build_tool_call_callback_payloads,
    build_tool_result_messages,
    emit_callback_safe,
    extract_native_tool_calls,
    normalize_callback_result,
    resolve_max_tool_rounds,
)

BindingName = "LollmsBinding"


def _wire_shape(native: List[Any]) -> List[Dict[str, Any]]:
    """Normalize native tool_calls objects into OpenAI wire shape.

    Local helper used by ``LollmsBinding._generate_one_round`` when persisting
    the assistant tool-call turn for the next round. Kept private to this
    module to avoid importing the OpenAIBinding internals.
    """
    out: List[Dict[str, Any]] = []
    for tc in native or []:
        if isinstance(tc, dict):
            out.append(tc)
            continue
        try:
            out.append(
                {
                    "id": getattr(tc, "id", None),
                    "type": "function",
                    "function": {
                        "name": getattr(getattr(tc, "function", None), "name", ""),
                        "arguments": getattr(getattr(tc, "function", None), "arguments", ""),
                    },
                }
            )
        except Exception:
            continue
    return out

_NIM_FUNCTION_NAME_PLACEHOLDER = "23d4f03a-b8a6-4adb-a183-7daa083a09cc"


def _read_file_as_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _extract_markdown_path(s):
    s = s.strip()
    if s.startswith("[") and s.endswith(")"):
        lb, rb = s.find("["), s.find("]")
        if lb != -1 and rb != -1 and rb > lb:
            return s[lb + 1 : rb].strip()
    return s


def _guess_mime_from_name(name, default="image/jpeg"):
    mime, _ = mimetypes.guess_type(name)
    return mime or default


def _to_data_url(b64_str, mime):
    return f"data:{mime};base64,{b64_str}"


def _sanitize_system_images(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Enforces the OpenAI-compatible invariant: image content may only appear on
    user-role messages.

    Servers (OpenAI, vLLM, llama.cpp) reject the whole request with HTTP 400
    'System message cannot contain images.' when the system message carries
    image content. This guard extracts any system-role image blocks and moves
    them to the first user message (synthesizing one if none exists) so the
    vision context survives and the payload stays valid. No-op when clean.
    """
    def _extract_media(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        media: List[Dict[str, Any]] = []
        content = msg.get("content")
        if isinstance(content, list):
            texts: List[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif isinstance(part, dict) and part.get("type") in (
                    "image_url", "input_image", "video_url", "input_video",
                ):
                    media.append(part)
            if media:
                joined = "\n".join(t for t in texts if t.strip())
                msg["content"] = joined if joined else ""
        legacy_images = msg.pop("images", None)
        if legacy_images:
            media.extend(
                {"type": "image_url", "image_url": {"url": img}}
                if isinstance(img, str) else img
                for img in legacy_images
            )
        legacy_videos = msg.pop("videos", None)
        if legacy_videos:
            media.extend(
                {"type": "video_url", "video_url": {"url": vid}}
                if isinstance(vid, str) else vid
                for vid in legacy_videos
            )
        return media

    rescued: List[Dict[str, Any]] = []
    sanitized: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict) or str(msg.get("role", "")).lower() != "system":
            sanitized.append(msg)
            continue
        extracted = _extract_media(msg)
        if extracted:
            rescued.extend(extracted)
        sanitized.append(msg)

    if not rescued:
        return sanitized

    first_user_idx = next(
        (i for i, m in enumerate(sanitized) if isinstance(m, dict) and str(m.get("role", "")).lower() == "user"),
        None,
    )
    if first_user_idx is None:
        sanitized.append({"role": "user", "content": rescued})
        return sanitized

    target = sanitized[first_user_idx]
    content = target.get("content")
    if isinstance(content, str):
        target["content"] = [{"type": "text", "text": content}] + rescued
    elif isinstance(content, list):
        target["content"] = list(content) + rescued
    else:
        target["content"] = rescued
    return sanitized


def normalize_image_input(img: Any, default_mime: str = "image/jpeg", glm_format: bool = False) -> Dict[str, Any]:
    """
    Returns an OpenAI Chat Completions-compatible content block:
      { "type": "image_url", "image_url": { "url": "data:<mime>;base64,<...>" } }
    Accepts:
      - dict {'data': '<base64>', 'mime': 'image/png'}
      - dict {'path': 'path/to/img.png'}
      - dict {'url': 'https://...'}
      - string URL ('http://' or 'https://')
      - string data URL ('data:image/...')
      - string local file path
      - string raw base64
    """
    if isinstance(img, dict):
        if "url" in img and isinstance(img["url"], str):
            return {"type": "image_url", "image_url": {"url": img["url"]}}
        if "data" in img and isinstance(img["data"], str):
            mime = img.get("mime", default_mime)
            raw = img["data"]
            url = raw if raw.startswith(("http://", "https://", "data:")) else _to_data_url(raw, mime)
            return {"type": "image_url", "image_url": {"url": url}}
        if "path" in img and isinstance(img["path"], str):
            p = _extract_markdown_path(img["path"])
            b64 = _read_file_as_base64(p)
            mime = _guess_mime_from_name(p, default_mime)
            return {"type": "image_url", "image_url": {"url": _to_data_url(b64, mime)}}
        raise ValueError("Unsupported dict format for image input")

    if isinstance(img, str):
        s = _extract_markdown_path(img)
        if s.startswith(("http://", "https://", "data:")):
            return {"type": "image_url", "image_url": {"url": s}}
        if os.path.exists(s) or (":" in s and "\\" in s) or s.startswith(("/", ".")):
            b64 = _read_file_as_base64(s)
            mime = _guess_mime_from_name(s, default_mime)
            return {"type": "image_url", "image_url": {"url": _to_data_url(b64, mime)}}
        return {"type": "image_url", "image_url": {"url": _to_data_url(s, default_mime)}}

    raise ValueError("Unsupported image input type")


def normalize_video_input(video: Any, default_mime: str = "video/mp4") -> Dict[str, Any]:
    """
    Returns an OpenAI / vLLM Chat Completions API-compliant video content block:
      { "type": "video_url", "video_url": { "url": "data:<mime>;base64,<...>" } }
    Accepts URLs, local video files, data URLs, dicts, and raw base64 strings.
    """
    if isinstance(video, dict):
        if "url" in video and isinstance(video["url"], str):
            return {"type": "video_url", "video_url": {"url": video["url"]}}
        if "data" in video and isinstance(video["data"], str):
            mime = video.get("mime", default_mime)
            raw = video["data"]
            url = raw if raw.startswith(("http://", "https://", "data:")) else _to_data_url(raw, mime)
            return {"type": "video_url", "video_url": {"url": url}}
        if "path" in video and isinstance(video["path"], str):
            p = _extract_markdown_path(video["path"])
            b64 = _read_file_as_base64(p)
            mime = _guess_mime_from_name(p, default_mime)
            return {"type": "video_url", "video_url": {"url": _to_data_url(b64, mime)}}
        raise ValueError("Unsupported dict format for video input")

    if isinstance(video, str):
        s = _extract_markdown_path(video)
        if s.startswith(("http://", "https://", "data:")):
            return {"type": "video_url", "video_url": {"url": s}}
        if os.path.exists(s) or (":" in s and "\\" in s) or s.startswith(("/", ".")):
            b64 = _read_file_as_base64(s)
            mime = _guess_mime_from_name(s, default_mime)
            return {"type": "video_url", "video_url": {"url": _to_data_url(b64, mime)}}
        return {"type": "video_url", "video_url": {"url": _to_data_url(s, default_mime)}}

    raise ValueError("Unsupported video input type")


def extract_reasoning(obj: Any) -> Optional[str]:
    """
    Extracts reasoning/thinking content from an OpenAI delta or message object.
    Checks direct attributes, Pydantic v2 model_extra dictionaries, and dict representations.
    """
    if obj is None:
        return None

    candidate_keys = (
        "reasoning_content",
        "reasoning",
        "thinking",
        "reasoning_text",
        "thought",
        "thoughts",
    )

    if isinstance(obj, dict):
        for k in candidate_keys:
            val = obj.get(k)
            if val is not None and val != "":
                return str(val)
        return None

    for k in candidate_keys:
        try:
            val = getattr(obj, k, None)
            if val is not None and val != "":
                return str(val)
        except Exception:
            pass

    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict):
        for k in candidate_keys:
            val = model_extra.get(k)
            if val is not None and val != "":
                return str(val)

    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        for k in candidate_keys:
            val = obj_dict.get(k)
            if val is not None and val != "":
                return str(val)

    return None


class _StreamThinkingHandler:
    """
    Manages streaming chunks for OpenAI/LoLLMs-compatible endpoints to guarantee that:
    1. Dedicated reasoning fields (reasoning_content, reasoning, etc.) are wrapped
       in visible <think>...</think> tags and dispatched as MSG_TYPE_THOUGHT_CHUNK.
    2. In-content <think>...</think> tags are detected, streaming thoughts as
       MSG_TYPE_THOUGHT_CHUNK and answer text as MSG_TYPE_CHUNK, while preserving
       the <think> and </think> tags in the final output.
    3. When suppress_thinking=True, all thinking chunks and <think> blocks are
       completely silenced and excluded from output.
    """

    def __init__(
        self,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None,
        suppress_thinking: bool = False,
    ):
        self.callback = streaming_callback
        self.suppress_thinking = suppress_thinking
        self.in_dedicated_reasoning = False
        self.dedicated_reasoning_opened = False
        self.in_content_thinking = False
        self.buffer = ""
        self.output = ""
        # Reasoning is captured even when suppressed so the caller can rescue
        # a reasoning-only response (e.g. deepseek-reasoner with think=False)
        # instead of returning an empty string to the user.
        self._reasoning_capture: List[str] = []

    def process_reasoning(self, reasoning: str) -> bool:
        if not reasoning:
            return True

        self._reasoning_capture.append(reasoning)

        if self.suppress_thinking:
            return True

        if not self.in_dedicated_reasoning:
            self.in_dedicated_reasoning = True
            self.dedicated_reasoning_opened = True
            self.output += "<think>\n"

        self.output += reasoning
        if self.callback:
            from lollms_client.llm_bindings._tool_loop import emit_callback_safe
            if emit_callback_safe(
                self.callback, reasoning, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
            ) is False:
                return False

        return True

    def _close_dedicated_reasoning(self) -> bool:
        if self.in_dedicated_reasoning:
            self.in_dedicated_reasoning = False
            self.output += "\n</think>\n"
        return True

    def reasoning_snapshot(self) -> str:
        """Returns all reasoning text captured, including suppressed chunks."""
        return "".join(self._reasoning_capture)

    def process_content(self, content: str) -> bool:
        if not self._close_dedicated_reasoning():
            return False

        if not content:
            return True

        if self.dedicated_reasoning_opened:
            self.output += content
            if self.callback:
                from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                return emit_callback_safe(
                    self.callback, content, MSG_TYPE.MSG_TYPE_CHUNK, {}
                ) is not False
            return True

        text = self.buffer + content
        self.buffer = ""

        open_tag_re = re.compile(r'<(think|thinking)>', re.IGNORECASE)
        close_tag_re = re.compile(r'</(think|thinking)>', re.IGNORECASE)

        while text:
            if not self.in_content_thinking:
                m = open_tag_re.search(text)
                if m:
                    pre = text[:m.start()]
                    if pre:
                        self.output += pre
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if self.callback and emit_callback_safe(
                            self.callback, pre, MSG_TYPE.MSG_TYPE_CHUNK, {}
                        ) is False:
                            return False

                    tag = m.group(0)
                    if not self.suppress_thinking:
                        self.output += tag
                    self.in_content_thinking = True
                    if not self.suppress_thinking and self.callback:
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if emit_callback_safe(
                            self.callback, tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
                        ) is False:
                            return False

                    text = text[m.end():]
                else:
                    for i in range(min(len(text), 10), 0, -1):
                        suffix = text[-i:].lower()
                        if "<thinking"[:i] == suffix or "<think"[:i] == suffix:
                            self.buffer = text[-i:]
                            text = text[:-i]
                            break

                    if text:
                        self.output += text
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if self.callback and emit_callback_safe(
                            self.callback, text, MSG_TYPE.MSG_TYPE_CHUNK, {}
                        ) is False:
                            return False
                    break
            else:
                m = close_tag_re.search(text)
                if m:
                    thought_part = text[:m.start()]
                    if thought_part and not self.suppress_thinking:
                        self.output += thought_part
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if self.callback and emit_callback_safe(
                            self.callback, thought_part, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
                        ) is False:
                            return False

                    tag = m.group(0)
                    if not self.suppress_thinking:
                        self.output += tag
                    self.in_content_thinking = False
                    if not self.suppress_thinking and self.callback:
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if emit_callback_safe(
                            self.callback, tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
                        ) is False:
                            return False

                    text = text[m.end():]
                else:
                    for i in range(min(len(text), 11), 0, -1):
                        suffix = text[-i:].lower()
                        if "</thinking"[:i] == suffix or "</think"[:i] == suffix:
                            self.buffer = text[-i:]
                            text = text[:-i]
                            break

                    if text:
                        self.output += text
                        from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                        if self.callback and emit_callback_safe(
                            self.callback, text, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
                        ) is False:
                            return False
                    break

        return True

    def flush(self) -> str:
        self._close_dedicated_reasoning()

        if self.buffer:
            msg_type = MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK if self.in_content_thinking else MSG_TYPE.MSG_TYPE_CHUNK
            self.output += self.buffer
            if self.callback:
                from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                emit_callback_safe(self.callback, self.buffer, msg_type, {})
            self.buffer = ""

        if self.in_content_thinking:
            self.in_content_thinking = False
            if not self.suppress_thinking:
                close_tag = "\n</think>\n"
                self.output += close_tag
                if self.callback:
                    from lollms_client.llm_bindings._tool_loop import emit_callback_safe
                    emit_callback_safe(
                        self.callback, close_tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK, {}
                    )

        return self.output


class LollmsBinding(LollmsLLMBinding):
    def __init__(self, **kwargs):
        super().__init__(BindingName, **kwargs)

        host = kwargs.get("host_address", "http://localhost:9642").rstrip("/")
        if host.endswith("/lollms/v1"):
            host = host[: -len("/lollms/v1")].rstrip("/")
        elif host.endswith("/v1"):
            host = host[: -len("/v1")].rstrip("/")

        self.base_address = host
        self.open_ai_host_address = f"{self.base_address}/v1"
        self.lollms_host_address = f"{self.base_address}/lollms/v1"

        # Resolve the API key EARLY and unconditionally so no downstream call
        # (_init_client, _lollms_headers, _ensure_client) can ever raise
        # ``AttributeError: 'LollmsBinding' object has no attribute
        # 'service_key'`` on partially-initialised or freshly re-created
        # instances. An empty string is normalized to ``None`` so
        # ``self.service_key or "nokey"`` behaves correctly.
        self.service_key = kwargs.get("service_key") or os.getenv("LOLLMS_API_KEY") or None

        raw_verify_ssl = kwargs.get("verify_ssl_certificate", True)
        if isinstance(raw_verify_ssl, str):
            self.verify_ssl_certificate = raw_verify_ssl.lower().strip() not in ("false", "0", "no", "off", "")
        else:
            self.verify_ssl_certificate = bool(raw_verify_ssl)
        self.certificate_file_path = kwargs.get("certificate_file_path")

        # Compute the SSL verification object BEFORE any call that might touch
        # the network (e.g. model auto-detection). _init_client() reads
        # _verify_obj, so it must exist prior to _auto_detect_model_name().
        self.verify = True
        verify = True
        if (
            not self.verify_ssl_certificate
            or os.getenv("LOLLMS_SKIP_SSL_VERIFY", "").lower() in ("1", "true", "yes")
        ):
            self.verify = False
            verify = False
        elif self.certificate_file_path:
            cert_path = Path(self.certificate_file_path)
            if not cert_path.exists():
                raise FileNotFoundError(f"Certificate file not found: {cert_path}")
            ssl_context = ssl.create_default_context(cafile=str(cert_path))
            self.verify = str(cert_path)
            verify = ssl_context
        self._verify_obj = verify

        self.default_completion_format = kwargs.get(
            "default_completion_format", ELF_COMPLETION_FORMAT.Chat
        )
        # ---- MODEL-LEVEL capability defaults (fallback only) --------------
        # ``glm_image_embedding``, ``video_enabled`` and
        # ``supported_reasoning_efforts`` are MODEL parameters: they describe a
        # specific model's modality / reasoning capabilities and belong in the
        # model profile (``model_input_parameters`` of description.yaml),
        # NOT in the binding's server-level config (``global_input_parameters``).
        # ``lollms_core`` applies the profile values right after the binding
        # is built via ``setattr(binding, "glm_image_embedding", ...)`` etc.
        #
        # We still read them here so that a binding constructed DIRECTLY
        # (standalone script / docs example, no profile layer) has sane
        # defaults and never raises AttributeError — but the binding's YAML
        # no longer advertises them, so the configuration UI routes them to
        # the model profile where they belong.
        self.glm_image_embedding = bool(kwargs.get("glm_image_embedding", False))
        self.vision_enabled = bool(kwargs.get("vision_enabled", False))
        self.video_enabled = bool(kwargs.get("video_enabled", False))
        # ``supported_reasoning_efforts``: same story — model capability, not
        # server capability. Kept as a fallback for direct construction.
        # Records the exception from the most recent streamed-tools
        # non-stream fallback so the caller can classify a known, actionable
        # rejection (e.g. a context-window overflow) instead of silently
        # reporting an empty tool round.
        self._last_fallback_error: Optional[Exception] = None

        raw_efforts = kwargs.get("supported_reasoning_efforts")
        if isinstance(raw_efforts, str) and raw_efforts.strip():
            self.supported_reasoning_efforts = [s.strip() for s in raw_efforts.split(",") if s.strip()]
        elif isinstance(raw_efforts, list):
            self.supported_reasoning_efforts = raw_efforts
        else:
            default_efforts = ["low", "high", "max"] if self.glm_image_embedding else ["low", "medium", "high"]
            self.supported_reasoning_efforts = default_efforts

        self.is_vllm = kwargs.get("is_vllm", False)
        self.send_thinking_parameter = kwargs.get("send_thinking_parameter", True)
        self.thinking_effort_keyword = kwargs.get("thinking_effort_keyword", "enable_thinking")

        # _verify_obj was computed earlier so that _auto_detect_model_name()
        # (which runs during __init__ and calls _init_client) already knows
        # whether SSL verification is disabled.
        raw_model_name = kwargs.get("model_name")
        if raw_model_name:
            self.model_name = raw_model_name
        else:
            self.model_name = self._auto_detect_model_name()
            if not self.model_name:
                ASCIIColors.warning(
                    "[LollmsBinding] No model_name provided and auto-detection failed for "
                    f"host: {self.open_ai_host_address}. Generation methods will return an "
                    "error until a model is configured or the server becomes reachable."
                )

        self._init_client()
        self.completion_format = ELF_COMPLETION_FORMAT.Chat

    def _auto_detect_model_name(self) -> Optional[str]:
        """Attempts to discover the first available model from the server."""
        try:
            self._init_client()
            models = self.list_models()
            if models:
                # Prefer models that don't look like embeddings or system models
                generation_models = [m for m in models if not m["model_name"].startswith("text-embedding")]
                if generation_models:
                    return generation_models[0]["model_name"]
                return models[0]["model_name"]
        except Exception as e:
            ASCIIColors.warning(f"[LollmsBinding] Failed to auto-detect model: {e}")
        return None

    def _init_client(self) -> None:
        try:
            if hasattr(self, "_http_client") and self._http_client and not self._http_client.is_closed:
                self._http_client.close()
        except Exception:
            pass
        verify = getattr(self, "_verify_obj", True)
        self._http_client = httpx.Client(verify=verify, timeout=300.0)
        # Defensive: never assume ``service_key`` exists. A partially built
        # instance (or a subclass that calls ``_ensure_client`` before
        # ``__init__`` finishes) must still be able to client-init rather
        # than crash on a missing attribute.
        self.client = openai.OpenAI(
            api_key=getattr(self, "service_key", None) or "nokey",
            base_url=self.open_ai_host_address,
            http_client=self._http_client,
        )

    def _ensure_client(self) -> None:
        if not hasattr(self, "_http_client") or self._http_client is None or self._http_client.is_closed:
            self._init_client()

    def cancel(self) -> None:
        try:
            if hasattr(self, "_http_client") and self._http_client and not self._http_client.is_closed:
                self._http_client.close()
        except Exception as e:
            ASCIIColors.warning(f"[LollmsBinding] Error closing HTTP client during cancel: {e}")
        super().cancel()

    def reset_cancel(self) -> None:
        super().reset_cancel()
        self._ensure_client()

    def close(self) -> None:
        self.cancel()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _lollms_headers(self) -> dict:
        headers = {"Accept": "application/json"}
        service_key = getattr(self, "service_key", None)
        if service_key:
            headers["Authorization"] = f"Bearer {service_key}"
        return headers

    def _lollms_get(self, path: str, timeout: int = 10) -> dict:
        url = f"{self.lollms_host_address}{path}"
        response = requests.get(url, headers=self._lollms_headers(), timeout=timeout, verify=self.verify)
        if response.status_code == 401:
            ASCIIColors.error(f"[LollmsBinding] 401 Unauthorized on GET {path}.")
        response.raise_for_status()
        return response.json()

    def _lollms_post(self, path: str, payload: dict, timeout: int = 300) -> dict:
        url = f"{self.lollms_host_address}{path}"
        response = requests.post(url, json=payload, headers=self._lollms_headers(), timeout=timeout, verify=self.verify)
        if response.status_code == 401:
            ASCIIColors.error(f"[LollmsBinding] 401 Unauthorized on POST {path}.")
        response.raise_for_status()
        return response.json()

    def check_is_vllm(self) -> bool:
        """
        Determines whether the target server is a vLLM server.
        """
        if getattr(self, "is_vllm", False):
            return True
        if getattr(self, "_vllm_probed", False):
            return getattr(self, "_is_vllm_detected", False)

        self._vllm_probed = True
        self._is_vllm_detected = False

        probe_url = self.base_address or (
            self.open_ai_host_address[:-3] if self.open_ai_host_address and self.open_ai_host_address.endswith("/v1") else self.open_ai_host_address
        )
        if probe_url:
            try:
                endpoint = f"{probe_url.rstrip('/')}/version"
                r = requests.get(endpoint, timeout=1.0, verify=self.verify)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict) and "version" in data:
                        ASCIIColors.info(f"[LollmsBinding] Auto-detected vLLM server (version {data.get('version')}).")
                        self._is_vllm_detected = True
                        self.is_vllm = True
                        return True
            except Exception:
                pass

        return False

    def _apply_thinking_params(
        self,
        params: dict,
        effort: Optional[str],
        is_deactivated: bool
    ) -> dict:
        """
        Applies thinking / reasoning controls across LoLLMs, OpenAI, vLLM,
        Z.AI/GLM, and OpenAI-compatible engines.

        When thinking is deactivated (``think`` not True, or an explicit
        "off" effort), all reasoning / thinking controls are *omitted*
        entirely rather than set to ``False`` / ``"none"``. Several
        OpenAI-compatible endpoints (notably DeepSeek V4.1) forward
        ``chat_template_kwargs`` and validate them server-side — any
        non-conforming key there triggers a 400. Omission is the portable
        signal.
        """
        model_name_lower = (self.model_name or "").lower()
        is_glm = "glm" in model_name_lower
        is_reasoner_family = any(fam in model_name_lower for fam in ("o1", "o3", "o4", "gpt-5"))
        is_vllm = self.check_is_vllm()
        extra_body = params.setdefault("extra_body", {})

        normalized_effort = None
        if effort is not None:
            candidate = str(effort).strip().lower()
            if candidate not in ("none", "off", "disabled", "false", "0", ""):
                normalized_effort = "high" if candidate == "max" else candidate

        thinking_active = (not is_deactivated) and (normalized_effort is not None)

        if not thinking_active:
            # Omit every reasoning / thinking control. Servers use their
            # default behaviour, which is exactly what "no thinking controls"
            # means. Explicitly setting "none"/False breaks DeepSeek V4.1.
            params.pop("reasoning_effort", None)
            extra_body.pop("reasoning_effort", None)
            extra_body.pop("thinking", None)
            extra_body.pop("chat_template_kwargs", None)
        else:
            # Only OpenAI-native reasoning families and vLLM accept a
            # top-level reasoning_effort; forwarding it to other
            # OpenAI-compatible endpoints 400s.
            if is_vllm or is_reasoner_family:
                params["reasoning_effort"] = normalized_effort
                extra_body["reasoning_effort"] = normalized_effort
            else:
                params.pop("reasoning_effort", None)
                extra_body.pop("reasoning_effort", None)

            if self.send_thinking_parameter and not getattr(self, "glm_image_embedding", False):
                ctk = extra_body.setdefault("chat_template_kwargs", {})
                if self.thinking_effort_keyword == "reasoning_effort":
                    ctk["reasoning_effort"] = normalized_effort
                    ctk["enable_thinking"] = True
                else:
                    ctk[self.thinking_effort_keyword] = True
                    ctk["enable_thinking"] = True
                    ctk["thinking"] = True

            if is_glm:
                extra_body["thinking"] = {"type": "enabled"}
            else:
                extra_body["thinking"] = True

            if is_reasoner_family:
                params.pop("temperature", None)
                params.pop("top_p", None)

        # Never send an empty extra_body: some servers 400 on it and every
        # path below assumes the dict is meaningful only when non-empty.
        if not extra_body:
            params.pop("extra_body", None)

        return params

    def _apply_vllm_thinking_kwargs(self, params: dict, effort: Optional[str]) -> dict:
        is_deact = effort is None or str(effort).strip().lower() in ("none", "off", "disabled", "false", "0")
        return self._apply_thinking_params(params, effort, is_deact)

    def get_capabilities(self) -> Dict:
        try:
            return self._lollms_get("/capabilities", timeout=10)
        except Exception as e:
            ASCIIColors.warning(f"Failed to fetch capabilities: {e}")
            return {"capabilities": [], "active_bindings": {}}

    def lollms_listMountedPersonalities(self, host_address: str | None = None):
        base = self.lollms_host_address
        if host_address:
            h = host_address.rstrip("/")
            if h.endswith("/lollms/v1"):
                base = h
            elif h.endswith("/v1"):
                base = h[: -len("/v1")] + "/lollms/v1"
            else:
                base = h + "/lollms/v1"

        url = f"{base}/personalities"
        try:
            response = requests.get(url, headers=self._lollms_headers(), timeout=10, verify=self.verify)
            if response.status_code == 200:
                return response.json()
        except Exception as ex:
            return {"status": False, "error": str(ex)}

        return {"status": False, "error": f"Failed to list personalities: HTTP {response.status_code}"}

    def tokenize(self, text: str) -> list:
        if text is None:
            return []

        if not getattr(self, "_remote_tokenizer_healthy", True):
            try:
                return tiktoken.model.encoding_for_model("gpt-3.5-turbo").encode(text)
            except Exception:
                return []

        try:
            data = self._lollms_post("/tokenize", {"model": self.model_name, "text": text}, timeout=10)
            self._remote_tokenizer_healthy = True
            if "tokens" in data:
                return data["tokens"]
        except Exception as e:
            self._remote_tokenizer_healthy = False
            ASCIIColors.warning(f"Remote tokenization failed: {e}. Falling back to local tiktoken.")
        try:
            return tiktoken.model.encoding_for_model(self.model_name).encode(text)
        except Exception:
            return tiktoken.model.encoding_for_model("gpt-3.5-turbo").encode(text)

    def detokenize(self, tokens: list) -> str:
        if not tokens:
            return ""
        try:
            data = self._lollms_post("/detokenize", {"model": self.model_name, "tokens": tokens}, timeout=10)
            if "text" in data:
                return data["text"]
        except Exception as e:
            ASCIIColors.warning(f"Remote detokenization failed: {e}. Falling back to local tiktoken.")
        try:
            return tiktoken.model.encoding_for_model(self.model_name).decode(tokens)
        except Exception:
            return tiktoken.model.encoding_for_model("gpt-3.5-turbo").decode(tokens)

    def count_tokens(self, text: str) -> int:
        if text is None:
            return 0

        if not getattr(self, "_remote_tokenizer_healthy", True):
            try:
                return len(tiktoken.model.encoding_for_model("gpt-3.5-turbo").encode(text))
            except Exception:
                return len(text) // 4

        try:
            data = self._lollms_post("/tokenize", {"model": self.model_name, "text": text}, timeout=10)
            self._remote_tokenizer_healthy = True
            if "count" in data:
                return int(data["count"])
            elif "tokens" in data:
                return len(data["tokens"])
        except Exception as e:
            self._remote_tokenizer_healthy = False
            ASCIIColors.warning(f"Remote token count failed: {e}. Falling back to local count.")
        try:
            return len(tiktoken.model.encoding_for_model("gpt-3.5-turbo").encode(text))
        except Exception:
            return len(text) // 4

    def _get_ctx_size(self, model_name: Optional[str] = None) -> Optional[int]:
        target_model = model_name or self.model_name
        if not target_model:
            return self.default_ctx_size

        if not hasattr(self, "_ctx_size_failures"):
            self._ctx_size_failures = 0

        if self._ctx_size_failures >= 2:
            return 32000

        try:
            data = self._lollms_post("/context_size", {"model": target_model}, timeout=10)
            if "context_size" in data:
                size = int(data["context_size"])
                self._ctx_size_failures = 0
                return size
        except Exception as e:
            self._ctx_size_failures += 1
            if self._ctx_size_failures == 1:
                ASCIIColors.warning(f"Could not retrieve remote context size for '{target_model}': {e}.")
            return 4096

        return 4096

    def long_context_process(
        self,
        text: str,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        max_generation_tokens: int = 4096,
    ) -> str:
        payload = {
            "text": text,
            "prompt": prompt,
            "model": model or self.model_name,
            "max_generation_tokens": max_generation_tokens,
        }
        try:
            data = self._lollms_post("/long_context_process", payload, timeout=600)
            return data.get("result", "")
        except Exception as e:
            trace_exception(e)
            raise RuntimeError(f"Long context processing failed: {e}")

    def rag_list_databases(self) -> List[Dict]:
        try:
            data = self._lollms_get("/rag/databases", timeout=10)
            return data.get("data", [])
        except Exception as e:
            ASCIIColors.warning(f"Failed to list RAG databases: {e}")
            return []

    def rag_query(
        self,
        datastore_id: str,
        query: str,
        top_k: int = 10,
        min_similarity: float = 50.0,
    ) -> List[Dict]:
        payload = {
            "datastore_id": datastore_id,
            "query": query,
            "top_k": top_k,
            "min_similarity": min_similarity,
        }
        try:
            return self._lollms_post("/rag/query", payload, timeout=60)
        except Exception as e:
            trace_exception(e)
            raise RuntimeError(f"RAG query failed: {e}")

    def list_models_by_type(self, binding_type: str = "llm", binding_alias: Optional[str] = None) -> List[Dict]:
        params = {}
        if binding_alias:
            params["binding_alias"] = binding_alias
        try:
            url = f"{self.lollms_host_address}/{binding_type}/models"
            response = requests.get(
                url, headers=self._lollms_headers(), params=params, timeout=15, verify=self.verify
            )
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
        except Exception as e:
            ASCIIColors.warning(f"Failed to list {binding_type} models: {e}")
            return []

    def tts_generate(
        self,
        text: str,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        response_format: str = "mp3",
        speed: float = 1.0,
        language: Optional[str] = None,
        audio_sample: Optional[str] = None,
    ) -> bytes:
        payload: Dict = {
            "input": text,
            "response_format": response_format,
            "speed": speed,
        }
        if voice:
            payload["voice"] = voice
        if model:
            payload["model"] = model
        if language:
            payload["language"] = language
        if audio_sample:
            payload["audio_sample"] = audio_sample

        try:
            url = f"{self.open_ai_host_address}/audio/speech"
            response = requests.post(
                url, json=payload, headers=self._lollms_headers(), timeout=300, verify=self.verify
            )
            if response.status_code == 200:
                return response.content
        except Exception:
            pass

        url = f"{self.lollms_host_address}/audio/speech"
        response = requests.post(
            url, json=payload, headers=self._lollms_headers(), timeout=300, verify=self.verify
        )
        response.raise_for_status()
        return response.content

    def tts_list_voices(self) -> List[Dict]:
        try:
            data = self._lollms_get("/audio/voices", timeout=10)
            return data.get("data", [])
        except Exception as e:
            ASCIIColors.warning(f"Failed to list voices: {e}")
            return []

    def extract_text(self, file_b64: str, filename: str) -> str:
        payload = {"file": file_b64, "filename": filename}
        url = f"{self.open_ai_host_address}/extract_text"
        response = requests.post(
            url, json=payload, headers=self._lollms_headers(), timeout=120, verify=self.verify
        )
        response.raise_for_status()
        return response.json().get("text", "")

    def create_response(
        self,
        input_data,
        instructions: Optional[str] = None,
        tools: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        stream: bool = False,
        reasoning: Optional[Dict] = None,
    ) -> Dict:
        payload: Dict = {
            "model": self.model_name,
            "input": input_data,
            "stream": stream,
        }
        if instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if reasoning:
            payload["reasoning"] = reasoning

        url = f"{self.open_ai_host_address}/responses"
        response = requests.post(
            url, json=payload, headers=self._lollms_headers(), timeout=300, verify=self.verify
        )
        response.raise_for_status()
        return response.json()

    def _build_openai_params(self, messages: list = None, prompt: str = None, **kwargs) -> dict:
        model = kwargs.get("model", self.model_name)
        if "n_predict" in kwargs:
            kwargs["max_tokens"] = kwargs.pop("n_predict")

        restricted_families = ["gpt-5", "gpt-4o", "o1", "o3", "o4"]

        allowed_params = {
            "model", "messages", "temperature", "top_p", "n",
            "stop", "max_tokens", "presence_penalty", "frequency_penalty",
            "logit_bias", "stream", "user", "max_completion_tokens", "reasoning_effort",
        }

        if not model:
            raise ValueError("[LollmsBinding] No model name resolved.")

        params: Dict = {"model": model}
        if messages is not None:
            params["messages"] = messages
        if prompt is not None:
            params["prompt"] = prompt

        for k, v in kwargs.items():
            if k in allowed_params and v is not None:
                params[k] = v
            elif v is not None and kwargs.get("debug", False):
                ASCIIColors.warning(f"Removed unsupported OpenAI param '{k}'")

        model_lower = (model or "").lower()
        if any(fam in model_lower for fam in restricted_families):
            if "temperature" in params and params["temperature"] != 1:
                ASCIIColors.warning(f"{model} does not support temperature != 1. Overriding to 1.")
                params["temperature"] = 1
            if "top_p" in params:
                ASCIIColors.warning(f"{model} does not support top_p. Removing it.")
                params.pop("top_p")

        return params

    def generate_text(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        system_prompt: str = "",
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        repeat_last_n: Optional[int] = None,
        seed: Optional[int] = None,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None,
        split: Optional[bool] = False,
        user_keyword: Optional[str] = "!@>user:",
        ai_keyword: Optional[str] = "!@>assistant:",
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generate text from a single prompt (chat-completions endpoint).

        ``tools`` follows the OpenAI Chat Completions schema::

            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_weather",
                        "description": "Get current weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["location"],
                        },
                    },
                }
            ]

        ``tool_choice`` may be ``"auto"``, ``"none"``, ``"required"``, or a
        ``{"type": "function", "function": {"name": "..."}}`` dict.

        When ``tools`` is provided, the call is routed through the shared
        tool-calling loop which:
          1. Forwards any ``tool_calls`` (native or DSML-leaked) to the
             callback as ``<tool>{"name":..., "parameters":{...}}</tool>`` XML.
          2. If the callback returns ``{"tool_results": [...]}``, appends the
             assistant tool-call turn + matching ``role="tool"`` messages and
             re-invokes the model.
          3. Repeats until no more tool calls are requested, the callback
             returns ``False``, or ``MAX_TOOL_ROUNDS`` (8) is reached.

        Callback contract::

            True / None                          → continue
            False                                → abort
            {"tool_results": [                   → append tool results and
                {"tool_call_id": "call_abc",        re-invoke the model
                 "content": "{\\"temp\\":22}"},
                ...
            ]}

        Each ``tool_results`` entry MUST carry a ``tool_call_id`` matching a
        ``tool_call.id`` from the previous assistant turn.
        """
        if not self.model_name:
            return {"status": "error", "message": "[LollmsBinding] No model_name resolved. Please configure a model profile or set model_name in binding config."}

        self._ensure_client()
        count = 0
        output = ""

        if think is True:
            effort = self.get_effective_reasoning_effort(think=True, reasoning_effort=reasoning_effort)
            if effort is None or str(effort).strip().lower() in ("none", "off", "disabled", "false", "0", ""):
                is_thinking_deactivated = True
                effort = None
            else:
                is_thinking_deactivated = False
        else:
            is_thinking_deactivated = True
            effort = None

        ASCIIColors.info(
            f"[LollmsBinding.generate_text] think={think}, reasoning_effort={reasoning_effort} "
            f"-> effective_effort={effort}, deactivated={is_thinking_deactivated}"
        )

        messages = [{"role": "system", "content": system_prompt or "You are a helpful assistant."}]

        media_blocks = []
        if images:
            media_blocks.extend([normalize_image_input(img, glm_format=self.glm_image_embedding) for img in images])
        if videos:
            media_blocks.extend([normalize_video_input(vid) for vid in videos])

        if media_blocks:
            if split:
                messages += self.split_discussion(prompt, user_keyword=user_keyword, ai_keyword=ai_keyword)
                last = messages[-1]
                last["content"] = [{"type": "text", "text": last["content"]}] + media_blocks
            else:
                messages.append({
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}] + media_blocks,
                })
        else:
            # Plain-text turn: emit a bare string, not a content array. Several
            # OpenAI-compatible backends (llama.cpp server, older vLLM, and
            # some LoLLMS proxies) crash with HTTP 500 when a text-only turn
            # is sent as ``[{"type": "text", ...}]`` with no media attached.
            # The string form is universally accepted.
            if split:
                messages += self.split_discussion(prompt, user_keyword=user_keyword, ai_keyword=ai_keyword)
            else:
                messages.append({"role": "user", "content": prompt})

        # ── Tool-aware path: route through the shared loop so the callback
        # can return tool results and expect the binding to re-invoke.
        if tools:
            return self._run_tool_loop(
                messages,
                n_predict=n_predict,
                stream=stream,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                streaming_callback=streaming_callback,
                think=think,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                tools=tools,
                tool_choice=tool_choice,
                extra_kwargs=kwargs,
            )

        try:
            if self.completion_format == ELF_COMPLETION_FORMAT.Chat:
                params = self._build_openai_params(
                    messages=messages,
                    n_predict=n_predict,
                    stream=stream,
                    temperature=temperature,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    seed=seed,
                )

                self._apply_thinking_params(params, effort, is_thinking_deactivated)
                if reasoning_summary and reasoning_summary != "auto" and not is_thinking_deactivated:
                    params.setdefault("extra_body", {})["reasoning_summary"] = reasoning_summary

                try:
                    chat_completion = self.client.chat.completions.create(**params)
                except openai.BadRequestError as ex:
                    # Only retry on 400-class validation errors: the retry
                    # strips parameters that server-side validators reject.
                    # Retrying on 5xx (server crash, OOM, bad template) just
                    # re-sends the same broken payload — retry once with
                    # parameter stripping is still useful because some NIM /
                    # strict-schema endpoints return 500 for unknown params,
                    # so keep the retry but propagate the body if it fails.
                    trace_exception(ex)
                    if "max_tokens" in params:
                        params["max_completion_tokens"] = params.pop("max_tokens")
                    params.pop("top_p", None)
                    params.pop("frequency_penalty", None)
                    params.pop("reasoning_effort", None)
                    if "extra_body" in params and isinstance(params["extra_body"], dict):
                        params["extra_body"].pop("chat_template_kwargs", None)
                        params["extra_body"].pop("reasoning_effort", None)
                        params["extra_body"].pop("thinking", None)
                        if not params["extra_body"]:
                            params.pop("extra_body", None)
                    if effort is None or is_thinking_deactivated:
                        params["temperature"] = 1
                    chat_completion = self.client.chat.completions.create(**params)
                except openai.InternalServerError as ex:
                    # 5xx: server-side fault (bad chat template, model OOM,
                    # broken prompt rendering, or a semantically-empty agentic
                    # loop on the backend). Do NOT re-send the identical
                    # payload — surface the server body so the operator can
                    # read the real traceback from the backend log. Return a
                    # structured error dict (never raise) so the
                    # ``Union[str, dict]`` contract of this method is honored
                    # on every path.
                    #
                    # NOTE: ``trace_exception(ex)`` is deliberately DEFERRED
                    # until we know the error is NOT the recoverable
                    # "empty final answer" case. Dumping the full 500
                    # traceback for a condition we transparently recover from
                    # is pure log noise — it makes every successfully-recovered
                    # turn look like a crash in the operator's terminal.
                    server_body = getattr(ex, "body", None)
                    body_text = str(server_body or "").lower()

                    # ── RECOVERABLE: server-side "empty final answer" ──
                    # When the backend's agentic tool loop terminates with an
                    # empty answer, it is almost always a reasoning-only model
                    # under think=False whose reasoning was suppressed. The
                    # server body says so verbatim ("Enable think=True on the
                    # binding"). Retry ONCE with think=True so the server
                    # surfaces the reasoning instead of erroring, then return
                    # that content as a normal string. Only if the retry ALSO
                    # 500s (or still returns empty) do we surface the error.
                    if (
                        "empty final answer" in body_text
                        or "tool loop completed" in body_text
                    ) and not is_thinking_deactivated:
                        pass  # thinking was already active; nothing to escalate
                    elif (
                        "empty final answer" in body_text
                        or "tool loop completed" in body_text
                    ):
                        ASCIIColors.warning(
                            "[LollmsBinding.generate_text] Empty final answer "
                            "from backend tool loop (reasoning-only under "
                            "think=False). Retrying once with think=True."
                        )
                        try:
                            # Force STREAMING OFF for the recovery read: the
                            # retry is unwrapped via ``choices[0]`` below, so a
                            # Stream object would raise AttributeError.
                            retry_params = self._build_openai_params(
                                messages=messages,
                                n_predict=n_predict,
                                stream=False,
                                temperature=temperature,
                                top_p=top_p,
                                repeat_penalty=repeat_penalty,
                                seed=seed,
                            )
                            # Force reasoning ON — this is the documented fix.
                            self._apply_thinking_params(
                                retry_params,
                                reasoning_effort or "medium",
                                False,
                            )
                            if "tools" in params:
                                retry_params["tools"] = params["tools"]
                                retry_params["tool_choice"] = params.get(
                                    "tool_choice", "auto"
                                )
                            retry_completion = self.client.chat.completions.create(
                                **retry_params
                            )
                            # ``LollmsBinding`` has no ``finalize_non_stream_output``
                            # helper (that lives on ``OpenAIBinding``); inline the
                            # same normalization used by the primary non-stream
                            # path above so reasoning-only output is preserved.
                            retry_msg = retry_completion.choices[0].message
                            retry_reasoning = extract_reasoning(retry_msg)
                            retry_content = retry_msg.content or ""
                            if retry_reasoning and not retry_content.strip().startswith((" thinking", "<thinking>")):
                                retry_out = f" thinking\n{retry_reasoning}\n</think>\n\n{retry_content}"
                            else:
                                retry_out = retry_content
                            if retry_out.strip():
                                ASCIIColors.success(
                                    "[LollmsBinding.generate_text] 'Empty "
                                    "final answer' 500 recovered by think=True "
                                    "retry."
                                )
                                return retry_out
                            ASCIIColors.warning(
                                "[LollmsBinding.generate_text] think=True "
                                "retry still produced an empty answer."
                            )
                        except Exception as retry_err:
                            ASCIIColors.warning(
                                f"[LollmsBinding.generate_text] think=True "
                                f"retry after empty-answer 500 failed: "
                                f"{retry_err}"
                            )

                    # Non-recoverable 500: NOW surface the full traceback and
                    # the diagnostic error. (The recoverable path above
                    # returned already, so no traceback is ever emitted for a
                    # successfully-recovered turn.)
                    trace_exception(ex)
                    ASCIIColors.error(
                        f"[LollmsBinding] Server returned 500 Internal "
                        f"Server Error. This is a backend fault, not a client "
                        f"payload error. Check the inference server logs "
                        f"(model load failure, OOM, or chat template issues). "
                        f"Server body: {server_body}"
                    )
                    hint = self._classify_backend_error_body(server_body)
                    message = (
                        "[LollmsBinding] Backend returned 500 Internal Server "
                        "Error. This is a server-side fault. "
                        f"Server body: {server_body}"
                    )
                    if hint:
                        message = f"{message}\n\n{hint}"
                    if streaming_callback:
                        emit_callback_safe(
                            streaming_callback, message,
                            MSG_TYPE.MSG_TYPE_EXCEPTION, {},
                        )
                    return {
                        "status": "error",
                        "message": message,
                        "server_body": server_body,
                    }

                if stream:
                    handler = _StreamThinkingHandler(streaming_callback, suppress_thinking=is_thinking_deactivated)
                    accumulated_stream_tool_calls: Dict[int, Dict[str, Any]] = {}

                    for resp in chat_completion:
                        if self.is_cancelled():
                            break

                        if count >= (n_predict or float("inf")):
                            break

                        if not resp.choices:
                            continue

                        delta = resp.choices[0].delta
                        reasoning = extract_reasoning(delta)
                        content = getattr(delta, "content", "") or ""

                        # Accumulate tool-call deltas even when tools were not
                        # requested: some OpenAI-compatible backends emit
                        # unsolicited tool_calls. They are synthesized into
                        # <tool> XML below when native tools are disabled.
                        delta_tool_calls = getattr(delta, "tool_calls", None)
                        if delta_tool_calls:
                            accumulate_streamed_tool_deltas(
                                accumulated_stream_tool_calls, delta_tool_calls
                            )

                        if reasoning:
                            if not handler.process_reasoning(reasoning):
                                break
                            count += 1
                            continue

                        if content:
                            if not handler.process_content(content):
                                break
                            count += 1

                    output = self._finalize_stream_output(handler, streaming_callback)

                    if accumulated_stream_tool_calls:
                        synthesized = []
                        for idx in sorted(accumulated_stream_tool_calls.keys()):
                            tc = accumulated_stream_tool_calls[idx]
                            name = (tc.get("name") or "").strip()
                            if not name:
                                continue
                            tc_id = tc.get("id") or f"call_{idx}"
                            raw_args = tc.get("arguments") or ""
                            try:
                                tool_args = json.loads(raw_args) if raw_args else {}
                            except (json.JSONDecodeError, TypeError):
                                tool_args = {"raw": raw_args}
                            synthesized.append(
                                {
                                    "id": tc_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(tool_args),
                                    },
                                }
                            )
                        if synthesized:
                            output = self._synthesize_tool_xml_if_needed(
                                output, synthesized
                            )
                else:
                    message_obj = chat_completion.choices[0].message
                    reasoning = extract_reasoning(message_obj)
                    content = message_obj.content or ""

                    if reasoning and not content.strip().startswith((" thinking", "<thinking>")):
                        output = f"<think>\n{reasoning}\n</think>\n\n{content}"
                    else:
                        output = content

                    # Synthesize <tool> XML when native tool calling is not
                    # advertised but the backend still returned tool_calls.
                    output = self._synthesize_tool_xml_if_needed(
                        output, getattr(message_obj, "tool_calls", None)
                    )

                    has_native_tool_calls = bool(
                        getattr(message_obj, "tool_calls", None)
                    )
                    if not output.strip() and not has_native_tool_calls:
                        try:
                            fallback_text, fallback_acc = self._stream_fallback_non_streaming(
                                params, streaming_callback, is_thinking_deactivated
                            )
                            if fallback_text.strip():
                                ASCIIColors.warning(
                                    "[LollmsBinding.generate_text] Non-streaming "
                                    "response was empty; streaming fallback "
                                    "produced content."
                                )
                                output = fallback_text
                            if fallback_acc:
                                promoted = []
                                for idx in sorted(fallback_acc.keys()):
                                    tc = fallback_acc[idx]
                                    name = (tc.get("name") or "").strip()
                                    if not name:
                                        continue
                                    tc_id = tc.get("id") or f"call_{idx}"
                                    raw_args = tc.get("arguments") or ""
                                    try:
                                        tool_args = json.loads(raw_args) if raw_args else {}
                                    except (json.JSONDecodeError, TypeError):
                                        tool_args = {"raw": raw_args}
                                    promoted.append(
                                        {
                                            "id": tc_id,
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": json.dumps(tool_args),
                                            },
                                        }
                                    )
                                if promoted:
                                    native_tool_xml = LollmsLLMBinding.tool_calls_to_lollms_xml(promoted)
                                    if native_tool_xml:
                                        if output:
                                            output += "\n" + native_tool_xml
                                        else:
                                            output = native_tool_xml
                        except Exception as fb_err:
                            ASCIIColors.warning(
                                f"[LollmsBinding.generate_text] Non-streaming "
                                f"fallback failed: {fb_err}"
                            )
            else:
                params = self._build_openai_params(
                    prompt=prompt,
                    n_predict=n_predict,
                    stream=stream,
                    temperature=temperature,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    seed=seed,
                )
                try:
                    completion = self.client.completions.create(**params)
                except openai.BadRequestError as ex:
                    trace_exception(ex)
                    if "max_tokens" in params:
                        params["max_completion_tokens"] = params.pop("max_tokens")
                    params["temperature"] = 1
                    params.pop("top_p", None)
                    params.pop("frequency_penalty", None)
                    completion = self.client.completions.create(**params)
                except openai.InternalServerError as ex:
                    # Deferred trace (see the chat-completions handler above):
                    # only emit the full 500 traceback when the error is NOT a
                    # transparently-recoverable "empty final answer".
                    server_body = getattr(ex, "body", None)
                    body_text = str(server_body or "").lower()
                    # Same reasoning-only-under-think=False recovery as the
                    # chat-completions path above: retry once with think=True
                    # before surfacing a fatal error.
                    if (
                        ("empty final answer" in body_text
                         or "tool loop completed" in body_text)
                        and is_thinking_deactivated
                    ):
                        ASCIIColors.warning(
                            "[LollmsBinding.generate_text] Empty final answer "
                            "on /completions (reasoning-only under think=False). "
                            "Retrying once with think=True."
                        )
                        try:
                            retry_params = self._build_openai_params(
                                prompt=prompt,
                                n_predict=n_predict,
                                stream=stream,
                                temperature=temperature,
                                top_p=top_p,
                                repeat_penalty=repeat_penalty,
                                seed=seed,
                            )
                            self._apply_thinking_params(
                                retry_params,
                                reasoning_effort or "medium",
                                False,
                            )
                            retry_completion = self.client.completions.create(
                                **retry_params
                            )
                            if stream:
                                retry_text = ""
                                for resp in retry_completion:
                                    if self.is_cancelled():
                                        break
                                    word = getattr(resp.choices[0], "text", "") or ""
                                    if streaming_callback and not streaming_callback(
                                        word, MSG_TYPE.MSG_TYPE_CHUNK
                                    ):
                                        break
                                    if word:
                                        retry_text += word
                                if retry_text.strip():
                                    ASCIIColors.success(
                                        "[LollmsBinding.generate_text] "
                                        "'Empty final answer' 500 recovered "
                                        "by think=True retry."
                                    )
                                    return retry_text
                            else:
                                retry_out = retry_completion.choices[0].text or ""
                                if retry_out.strip():
                                    ASCIIColors.success(
                                        "[LollmsBinding.generate_text] "
                                        "'Empty final answer' 500 recovered "
                                        "by think=True retry."
                                    )
                                    return retry_out
                        except Exception as retry_err:
                            ASCIIColors.warning(
                                f"[LollmsBinding.generate_text] think=True "
                                f"retry after empty-answer 500 failed: "
                                f"{retry_err}"
                            )
                    # Non-recoverable 500: surface the full trace now.
                    trace_exception(ex)
                    ASCIIColors.error(
                        f"[LollmsBinding] Server returned 500 on /completions. "
                        f"Backend fault. Server body: {server_body}"
                    )
                    hint = self._classify_backend_error_body(server_body)
                    message = (
                        "[LollmsBinding] Backend returned 500 on "
                        "/completions. This is a server-side fault. "
                        f"Server body: {server_body}"
                    )
                    if hint:
                        message = f"{message}\n\n{hint}"
                    if streaming_callback:
                        emit_callback_safe(
                            streaming_callback, message,
                            MSG_TYPE.MSG_TYPE_EXCEPTION, {},
                        )
                    return {
                        "status": "error",
                        "message": message,
                        "server_body": server_body,
                    }

                if stream:
                    for resp in completion:
                        if self.is_cancelled():
                            break
                        if count >= (n_predict or float("inf")):
                            break
                        word = getattr(resp.choices[0], "text", "") or ""
                        if streaming_callback and not streaming_callback(word, MSG_TYPE.MSG_TYPE_CHUNK):
                            break
                        if word:
                            output += word
                            count += 1
                else:
                    output = completion.choices[0].text

        except openai.BadRequestError as e:
            ASCIIColors.error(f"[LollmsBinding] Request rejected 400: {e}")
            # Surface the actionable remediation for known server-side
            # tool-calling misconfigurations (vLLM missing --tool-call-parser,
            # etc.) so the caller never sees a bare "model does not support
            # tools" message when the real cause is a server launch flag.
            hint = self._classify_tool_server_error(e)
            if hint:
                return {
                    "status": "error",
                    "message": f"Server misconfiguration detected: {hint}",
                    "server_body": getattr(e, "body", None),
                }
            raise
        except Exception as e:
            trace_exception(e)
            err_msg = f"An error occurred with the OpenAI API: {e}"
            hint = self._classify_tool_server_error(e)
            if hint:
                err_msg = f"{err_msg}\n\n{hint}"
            if streaming_callback:
                emit_callback_safe(streaming_callback, err_msg, MSG_TYPE.MSG_TYPE_EXCEPTION, {})
            return {"status": "error", "message": err_msg, "server_body": getattr(e, "body", None)}

        # ── Empty-answer guard for generate_text ──
        # A reasoning-only model under think=False can produce an empty
        # `output`. Do not return a bare "" (which surfaces as a silent empty
        # turn); retry once with think=True and fall back to a legible
        # placeholder string rather than a fatal error dict.
        if isinstance(output, str) and not output.strip():
            if effort is None or is_thinking_deactivated:
                ASCIIColors.warning(
                    "[LollmsBinding.generate_text] Empty output under "
                    "think=False. Retrying once with think=True."
                )
                try:
                    params_retry = self._build_openai_params(
                        messages=messages,
                        n_predict=n_predict,
                        stream=False,
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=repeat_penalty,
                        seed=seed,
                    )
                    self._apply_thinking_params(
                        params_retry, reasoning_effort or "medium", False
                    )
                    retry_completion = self.client.chat.completions.create(
                        **params_retry
                    )
                    retry_msg = retry_completion.choices[0].message
                    retry_reasoning = extract_reasoning(retry_msg)
                    retry_content = retry_msg.content or ""
                    # Inline normalization (LollmsBinding has no
                    # ``finalize_non_stream_output`` helper).
                    if retry_reasoning and not retry_content.strip().startswith((" thinking", "<thinking>")):
                        retry_out = f"<think>\n{retry_reasoning}\n</think>\n\n{retry_content}"
                    else:
                        retry_out = retry_content
                    if retry_out.strip():
                        ASCIIColors.warning(
                            "[LollmsBinding.generate_text] Empty output "
                            "recovered by think=True retry."
                        )
                        return retry_out
                except Exception as retry_err:
                    ASCIIColors.warning(
                        f"[LollmsBinding.generate_text] think=True retry "
                        f"failed: {retry_err}"
                    )
            ASCIIColors.warning(
                "[LollmsBinding.generate_text] Empty output persisted after "
                "retry. Returning a graceful placeholder instead of a fatal "
                "error."
            )
            return (
                "[The model returned an empty response — no content, no "
                "reasoning, and (if tools were passed) no tool_calls. Most "
                "common cause: a reasoning-only model under think=False "
                "(DeepSeek V4.1/R1, QwQ, o-series). Retry with think=True, "
                "raise n_predict, or use a tool-capable model.]"
            )

        return output

    def _run_generate_once(
        self,
        params: dict,
        *,
        stream: Optional[bool],
        n_predict: Optional[int],
        is_thinking_deactivated: bool,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]],
        count_ref: Optional[List[int]] = None,
    ) -> Union[str, dict]:
        """
        Execute a single chat-completions request (as used by
        ``generate_text``'s thinking ladder) and drain its response. Never
        raises; returns the answer string (possibly ``""``) or an error dict.
        """
        count_ref = count_ref if count_ref is not None else [0]
        try:
            try:
                chat_completion = self.client.chat.completions.create(**params)
            except Exception:
                if "max_tokens" in params:
                    params["max_completion_tokens"] = params.pop("max_tokens")
                params.pop("top_p", None)
                params.pop("frequency_penalty", None)
                params.pop("reasoning_effort", None)
                if "extra_body" in params and isinstance(params["extra_body"], dict):
                    params["extra_body"].pop("chat_template_kwargs", None)
                    params["extra_body"].pop("reasoning_effort", None)
                    params["extra_body"].pop("thinking", None)
                    if not params["extra_body"]:
                        params.pop("extra_body", None)
                if is_thinking_deactivated:
                    params["temperature"] = 1
                chat_completion = self.client.chat.completions.create(**params)

            if stream:
                handler = _StreamThinkingHandler(
                    streaming_callback, suppress_thinking=is_thinking_deactivated
                )
                for resp in chat_completion:
                    if self.is_cancelled():
                        break
                    if count_ref[0] >= (n_predict or float("inf")):
                        break
                    if not resp.choices:
                        continue
                    delta = resp.choices[0].delta
                    reasoning = extract_reasoning(delta)
                    content = getattr(delta, "content", "") or ""
                    if reasoning:
                        if not handler.process_reasoning(reasoning):
                            break
                        count_ref[0] += 1
                        continue
                    if content:
                        if not handler.process_content(content):
                            break
                        count_ref[0] += 1
                return self._finalize_stream_output(handler, streaming_callback)

            message_obj = chat_completion.choices[0].message
            reasoning = extract_reasoning(message_obj)
            content = message_obj.content or ""
            output = self.finalize_non_stream_output(
                content, reasoning, is_thinking_deactivated
            )

            # Some OpenAI-compatible deployments only populate streaming
            # responses; when the non-streaming twin yields an empty body we
            # retry the exact same payload in streaming mode.
            if not output.strip():
                try:
                    fallback_text, _ = self._stream_fallback_non_streaming(
                        params, streaming_callback, is_thinking_deactivated
                    )
                    if fallback_text.strip():
                        ASCIIColors.warning(
                            "[LollmsBinding._run_generate_once] Non-streaming "
                            "response was empty; streaming fallback produced "
                            "content."
                        )
                        output = fallback_text
                except Exception as fb_err:
                    ASCIIColors.warning(
                        f"[LollmsBinding._run_generate_once] Non-streaming "
                        f"fallback failed: {fb_err}"
                    )

            if not output.strip():
                return {
                    "status": "error",
                    "message": (
                        "Model returned an empty non-streaming response and "
                        "the streaming fallback also produced no content. "
                        "The endpoint may be rejecting this request shape."
                    ),
                }
            return output
        except openai.BadRequestError as e:
            ASCIIColors.error(f"[LollmsBinding] Request rejected 400: {e}")
            return {"status": "error", "message": str(e), "server_body": getattr(e, "body", None)}
        except Exception as e:
            trace_exception(e)
            err_msg = f"An error occurred with the OpenAI API: {e}"
            if streaming_callback:
                emit_callback_safe(streaming_callback, err_msg, MSG_TYPE.MSG_TYPE_EXCEPTION, {})
            return {"status": "error", "message": err_msg, "server_body": getattr(e, "body", None)}

    def generate_from_messages(
        self,
        messages: List[Dict],
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None,
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generate text from a full OpenAI-style message list, using the
        OpenAI Chat Completions tool-calling lifecycle.

        ``tools`` follows the OpenAI Chat Completions schema::

            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_weather",
                        "description": "Get current weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["location"],
                        },
                        "strict": True,
                    },
                }
            ]

        ``tool_choice`` may be ``"auto"``, ``"none"``, ``"required"``, or a
        ``{"type": "function", "function": {"name": "..."}}`` dict. When
        ``tools`` is provided and ``tool_choice`` is omitted, ``"auto"`` is
        used.

        Lifecycle (complying with the documented OpenAI protocol):

        1. Model evaluates the conversation and may return ``tool_calls``.
           DSML-leaked blocks (``<｜DSML｜ invoke>...</｜DSML｜>``) are
           translated to ``<tool>{"name":..., "parameters":{...}}</tool>``
           XML and treated identically to native tool calls.
        2. Each call is forwarded to the callback as
           ``<tool>{"name":..., "parameters":{...}}</tool>`` XML.
        3. If the callback returns ``{"tool_results": [...]}``, the binding
           appends the assistant tool-call turn + a matching ``role="tool"``
           message per result, then re-invokes the model for the next round.
        4. The loop terminates when the model emits no tool calls, the
           callback returns ``False``, or ``MAX_TOOL_ROUNDS`` (8) is reached.

        Callback contract::

            True / None                          → continue; output unchanged
            False                                → abort the call
            {"tool_results": [                   → binding appends the tool
                {"tool_call_id": "call_abc",        results and re-invokes
                 "content": "{\\"temp\\":22}"},            the model
                ...
            ]}

        Tool results MUST carry a ``tool_call_id`` matching one of the
        ``tool_calls`` returned by the previous assistant turn. Entries
        without a ``tool_call_id`` are dropped. ``content`` may be any
        serializable value; it is coerced to a JSON string when not already
        a string.

        Backward compatible: callbacks returning ``bool`` keep working.
        """
        if not self.model_name:
            return {"status": "error", "message": "[LollmsBinding] No model_name resolved. Please configure a model profile or set model_name in binding config."}

        self._ensure_client()
        _OPENAI_ROLE_MAP = {
            "system": "system", "developer": "developer", "user": "user",
            "assistant": "assistant", "tool": "tool", "function": "function",
            "admin": "system", "root": "system", "manager": "system",
            "supervisor": "system", "controller": "system", "orchestrator": "system",
            "planner": "system", "critic": "assistant", "refiner": "assistant",
            "reviewer": "assistant", "validator": "assistant", "executor": "assistant",
            "worker": "assistant", "agent": "assistant", "bot": "assistant",
            "ai": "assistant", "human": "user", "guest": "user",
            "client": "user", "customer": "user", "operator": "user",
        }

        def normalize_message(msg: Dict) -> Dict:
            raw_role = msg.get("role", "user") or "user"
            role = _OPENAI_ROLE_MAP.get(raw_role.lower(), "user")
            content = msg.get("content", "")
            text_parts = []
            images = []
            videos = []

            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif item.get("type") in ("input_image", "image_url"):
                        val = item.get("image_url")
                        if isinstance(val, dict):
                            val = val.get("url") or val.get("base64")
                        if isinstance(val, str) and val:
                            images.append(val)
                    elif item.get("type") in ("video_url", "video", "input_video"):
                        val = item.get("video_url") or item.get("video")
                        if isinstance(val, dict):
                            val = val.get("url") or val.get("base64")
                        if isinstance(val, str) and val:
                            videos.append(val)

            if "images" in msg and msg["images"]:
                images.extend(msg["images"])
            if "videos" in msg and msg["videos"]:
                videos.extend(msg["videos"])

            text_content = "\n".join(p for p in text_parts if p.strip())

            if not images and not videos:
                return {"role": role, "content": text_content}

            openai_content = []
            if text_content:
                openai_content.append({"type": "text", "text": text_content})
            for img in images:
                img_block = normalize_image_input(img, glm_format=self.glm_image_embedding)
                openai_content.append(img_block)
            for vid in videos:
                vid_block = normalize_video_input(vid)
                openai_content.append(vid_block)
            return {"role": role, "content": openai_content}

        openai_messages = [normalize_message(m) for m in messages]
        # ── 🛡️ SYSTEM-IMAGE ROLE GUARD (400 defense-in-depth) ──
        # normalize_message can leave image content on the system role when
        # the caller attached images to a system message; OpenAI-compatible
        # servers 400-reject such payloads. Move system images to the first
        # user message before the wire call.
        openai_messages = _sanitize_system_images(openai_messages)

        raw_tools = tools
        sanitized_tools = None
        if raw_tools and isinstance(raw_tools, list):
            sanitized_tools = []
            for tool in raw_tools:
                if not isinstance(tool, dict):
                    continue
                if "id" in tool and len(str(tool["id"])) == 36 and "-" in str(tool["id"]):
                    tool.pop("id", None)
                if "function" in tool:
                    func_def = tool["function"]
                    func_def["strict"] = False
                    if "name" in func_def and isinstance(func_def["name"], str):
                        func_def["name"] = func_def["name"].replace(
                            _NIM_FUNCTION_NAME_PLACEHOLDER, "lcp_tool"
                        )
                sanitized_tools.append(tool)

        params: Dict = {
            "model": self.model_name,
            "messages": openai_messages,
            "max_tokens": n_predict,
            "n": 1,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": repeat_penalty,
            "stream": stream,
        }
        if seed is not None:
            params["seed"] = seed

        if sanitized_tools:
            params["tools"] = sanitized_tools
            params["tool_choice"] = "auto"

        if "extra_body" in kwargs and isinstance(kwargs["extra_body"], dict):
            params.setdefault("extra_body", {}).update(kwargs["extra_body"])

        if self.check_is_vllm():
            extra_body = params.setdefault("extra_body", {})
            effective_top_k = top_k if top_k is not None else kwargs.get("top_k")
            if effective_top_k is not None:
                extra_body.setdefault("top_k", effective_top_k)
            if repeat_penalty is not None:
                extra_body.setdefault("repetition_penalty", repeat_penalty)
            if "min_tokens" in kwargs and kwargs["min_tokens"] is not None:
                extra_body.setdefault("min_tokens", kwargs["min_tokens"])

        params = {k: v for k, v in params.items() if v is not None}

        if think is True:
            effort = self.get_effective_reasoning_effort(think=True, reasoning_effort=reasoning_effort)
            if effort is None or str(effort).strip().lower() in ("none", "off", "disabled", "false", "0", ""):
                is_thinking_deactivated = True
                effort = None
            else:
                is_thinking_deactivated = False
        else:
            is_thinking_deactivated = True
            effort = None

        ASCIIColors.debug(
            f"[LollmsBinding.generate_from_messages] think={think}, reasoning_effort={reasoning_effort} "
            f"-> effective_effort={effort}, deactivated={is_thinking_deactivated}"
        )

        self._apply_thinking_params(params, effort, is_thinking_deactivated)
        if reasoning_summary and reasoning_summary != "auto" and not is_thinking_deactivated:
            params.setdefault("extra_body", {})["reasoning_summary"] = reasoning_summary

        # ── Tool-aware path: route through the shared loop so the callback
        # can return tool results and expect the binding to re-invoke.
        if tools:
            return self._run_tool_loop(
                messages,
                n_predict=n_predict,
                stream=stream,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                streaming_callback=streaming_callback,
                think=think,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                tools=tools,
                tool_choice=tool_choice,
                extra_kwargs=kwargs,
            )

        output = ""

        try:
            try:
                completion = self.client.chat.completions.create(**params)
            except Exception as ex:
                trace_exception(ex)
                if (
                    isinstance(ex, openai.NotFoundError)
                    and "Function" in str(ex)
                    and "Not found for account" in str(ex)
                ):
                    ASCIIColors.warning(
                        "[NIM Strict Validation] Intercepted 404 Function Not Found. Retrying without tools array."
                    )
                    params.pop("tools", None)
                    params.pop("tool_choice", None)
                    completion = self.client.chat.completions.create(**params)
                else:
                    if "max_tokens" in params:
                        params["max_completion_tokens"] = params.pop("max_tokens")
                    params.pop("top_p", None)
                    params.pop("frequency_penalty", None)
                    params.pop("presence_penalty", None)
                    params.pop("reasoning_effort", None)
                    if "extra_body" in params and isinstance(params["extra_body"], dict):
                        params["extra_body"].pop("chat_template_kwargs", None)
                        params["extra_body"].pop("reasoning_effort", None)
                        params["extra_body"].pop("thinking", None)
                        if not params["extra_body"]:
                            params.pop("extra_body", None)
                    if effort is None or is_thinking_deactivated:
                        params["temperature"] = 1
                    try:
                        completion = self.client.chat.completions.create(**params)
                    except Exception as ex2:
                        # Surface WHAT the server rejected — a bare
                        # "Error code: 400" is unactionable.
                        try:
                            _body = getattr(ex2, "body", None) or getattr(ex2, "response", None)
                            _detail = str(_body)[:800] if _body is not None else ""
                        except Exception:
                            _detail = ""
                        ASCIIColors.error(
                            "[LollmsBinding] request rejected by the server: "
                            f"{type(ex2).__name__}: {str(ex2)[:400]}"
                            + (f"\n  server response: {_detail}" if _detail else "")
                        )
                        # A multimodal (image/video) payload is the most common
                        # cause of a 400 on non-VLM endpoints (e.g. a text-only
                        # remote model). Retry ONCE with all media stripped so
                        # the turn still completes instead of stalling.
                        _has_media = any(
                            isinstance(m.get("content"), list)
                            and any(isinstance(p, dict) and p.get("type") in (
                                "image_url", "input_image", "video_url", "input_video")
                                for p in m["content"])
                            for m in params.get("messages", []) if isinstance(m, dict)
                        )
                        if _has_media:
                            ASCIIColors.warning(
                                "[LollmsBinding] The model/server rejected the multimodal "
                                "payload — retrying TEXT-ONLY (the image was dropped)."
                            )
                            for m in params.get("messages", []):
                                if not isinstance(m, dict):
                                    continue
                                c = m.get("content")
                                if isinstance(c, list):
                                    _texts = [p.get("text", "") for p in c
                                              if isinstance(p, dict) and p.get("type") == "text"]
                                    m["content"] = "\n".join(t for t in _texts if t).strip() or (
                                        "[image omitted — the model rejected it]"
                                    )
                            completion = self.client.chat.completions.create(**params)
                        else:
                            raise

            if stream:
                handler = _StreamThinkingHandler(streaming_callback, suppress_thinking=is_thinking_deactivated)

                for chunk in completion:
                    if self.is_cancelled():
                        break
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    reasoning = extract_reasoning(delta)
                    content = getattr(delta, "content", "") or ""

                    if reasoning:
                        if not handler.process_reasoning(reasoning):
                            break
                        continue

                    if content:
                        if not handler.process_content(content):
                            break

                output = self._finalize_stream_output(handler, streaming_callback)
            else:
                message_obj = completion.choices[0].message
                reasoning = extract_reasoning(message_obj)
                content = message_obj.content or ""

                if is_thinking_deactivated:
                    output = re.sub(r'<(?:think|thinking)>[\s\S]*?</(?:think|thinking)>', '', content, flags=re.IGNORECASE).strip()
                elif reasoning and not content.strip().startswith((" thinking", "<thinking>")):
                    output = f"<think>\n{reasoning}\n</think>\n\n{content}"
                else:
                    output = content

                if hasattr(message_obj, "tool_calls") and message_obj.tool_calls:
                    native_tool_xml = LollmsLLMBinding.tool_calls_to_lollms_xml(message_obj.tool_calls)
                    if native_tool_xml:
                        if output:
                            output += "\n" + native_tool_xml
                        else:
                            output = native_tool_xml

                if not output.strip() and not (
                    hasattr(message_obj, "tool_calls") and message_obj.tool_calls
                ):
                    try:
                        fallback_text, fallback_acc = self._stream_fallback_non_streaming(
                            params, streaming_callback, is_thinking_deactivated
                        )
                        if fallback_text.strip():
                            ASCIIColors.warning(
                                "[LollmsBinding.generate_from_messages] Non-streaming "
                                "response was empty; streaming fallback produced content."
                            )
                            output = fallback_text
                        if fallback_acc:
                            promoted = []
                            for idx in sorted(fallback_acc.keys()):
                                tc = fallback_acc[idx]
                                name = (tc.get("name") or "").strip()
                                if not name:
                                    continue
                                tc_id = tc.get("id") or f"call_{idx}"
                                raw_args = tc.get("arguments") or ""
                                try:
                                    tool_args = json.loads(raw_args) if raw_args else {}
                                except (json.JSONDecodeError, TypeError):
                                    tool_args = {"raw": raw_args}
                                promoted.append(
                                    {
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(tool_args),
                                        },
                                    }
                                )
                            if promoted:
                                native_tool_xml = LollmsLLMBinding.tool_calls_to_lollms_xml(promoted)
                                if native_tool_xml:
                                    if output:
                                        output += "\n" + native_tool_xml
                                    else:
                                        output = native_tool_xml
                    except Exception as fb_err:
                        ASCIIColors.warning(
                            f"[LollmsBinding.generate_from_messages] Non-streaming "
                            f"fallback failed: {fb_err}"
                        )

        except Exception as e:
            trace_exception(e)
            err_msg = f"An error occurred with the OpenAI API: {e}"
            if streaming_callback:
                streaming_callback(err_msg, MSG_TYPE.MSG_TYPE_EXCEPTION)
            return {"status": "error", "message": err_msg, "server_body": getattr(e, "body", None)}

        # ── Empty-answer guard for generate_from_messages ──
        # Same reasoning-only-under-think=False pathology as generate_text;
        # never return a bare "" from a plain chat turn. Retry once with
        # think=True, then fall back to a graceful placeholder string.
        if isinstance(output, str) and not output.strip():
            ASCIIColors.warning(
                "[LollmsBinding.generate_from_messages] Empty output. "
                "Retrying once with think=True to recover reasoning-only "
                "output."
            )
            try:
                retry_params = dict(params)
                retry_params.pop("extra_body", None)
                retry_params["stream"] = False
                self._apply_thinking_params(
                    retry_params, reasoning_effort or "medium", False
                )
                retry_completion = self.client.chat.completions.create(
                    **retry_params
                )
                retry_msg = retry_completion.choices[0].message
                retry_reasoning = extract_reasoning(retry_msg)
                retry_content = retry_msg.content or ""
                # Inline normalization (LollmsBinding has no
                # ``finalize_non_stream_output`` helper).
                if retry_reasoning and not retry_content.strip().startswith((" thinking", "<thinking>")):
                    retry_out = f"<think>\n{retry_reasoning}\n</think>\n\n{retry_content}"
                else:
                    retry_out = retry_content
                if retry_out.strip():
                    ASCIIColors.warning(
                        "[LollmsBinding.generate_from_messages] Empty "
                        "output recovered by think=True retry."
                    )
                    return retry_out
            except Exception as retry_err:
                ASCIIColors.warning(
                    f"[LollmsBinding.generate_from_messages] think=True retry "
                    f"failed: {retry_err}"
                )
            ASCIIColors.warning(
                "[LollmsBinding.generate_from_messages] Empty output "
                "persisted after retry. Returning a graceful placeholder."
            )
            return (
                "[The model returned an empty response — no content, no "
                "reasoning, and no tool_calls. Most common cause: a "
                "reasoning-only model under think=False (DeepSeek V4.1/R1, "
                "QwQ, o-series). Retry with think=True, or raise n_predict.]"
            )

        return output

    def _classify_backend_error_body(self, server_body: Any) -> Optional[str]:
        """
        Translate a backend 500 body into an actionable remediation hint.

        The LoLLMS server (and other OpenAI-compatible proxies that chain a
        native agentic loop) returns 500 with a ``detail`` string when the
        tool loop terminates without content, reasoning, or ``tool_calls``.
        This is a *configuration* failure, not a transient fault — surface
        the exact fix so operators stop chasing a phantom server crash.

        Returns ``None`` when the body does not match a known pattern.
        """
        if not server_body:
            return None
        text = str(server_body)
        lowered = text.lower()

        if (
            "empty final answer" in lowered
            or "tool loop completed" in lowered
        ):
            return (
                "Diagnosis: the backend's internal tool loop terminated with "
                "an EMPTY final answer (no content, no reasoning, and no "
                "tool_calls on the last round). This is a backend/model-side "
                "capability issue, not a client payload error. Fixes:\n"
                "  • Enable think=True on this call so reasoning-only outputs "
                "are surfaced instead of suppressed.\n"
                "  • Ensure the server is launched with tool-calling enabled "
                "for the selected model (vLLM: `--enable-auto-tool-choice "
                "--tool-call-parser <family>`; llama.cpp/Ollama: a chat "
                "template that exposes the tools array).\n"
                "  • If the model family does not support native tool "
                "calling, use a tool-capable model or disable the backend's "
                "agentic loop for this request."
            )

        if "model not found" in lowered or "no such model" in lowered:
            return (
                "Diagnosis: the requested model is not loaded on the backend. "
                "Verify `model_name` in your binding profile or load the model "
                "via the server's management endpoint."
            )

        if "out of memory" in lowered or "cuda oom" in lowered or "oom" in lowered:
            return (
                "Diagnosis: the backend ran out of GPU/CPU memory while "
                "serving the request. Reduce context size, lower batch size, "
                "or switch to a smaller/quantized model."
            )

        return None

    def _synthesize_tool_xml_if_needed(
        self,
        content: str,
        native_tool_calls: Optional[List[Any]],
    ) -> str:
        """
        When native tool calling is NOT advertised by this binding
        (``native_tools_enabled is False``) but the backend still emits
        native ``tool_calls`` (some OpenAI-compatible servers do this
        unsolicited), translate them into the Lollms ``<tool>{json}</tool>``
        XML protocol so the XML tooling layer can pick them up.

        The XML block is appended on a NEW LINE after the visible content.
        When ``native_tools_enabled`` is True the native lifecycle already
        owns the tool calls, so this is a no-op.
        """
        if getattr(self, "native_tools_enabled", False):
            return content
        if not native_tool_calls:
            return content

        try:
            xml = LollmsLLMBinding.tool_calls_to_lollms_xml(native_tool_calls)
        except Exception as e:
            ASCIIColors.warning(
                f"[LollmsBinding] Failed to synthesize <tool> XML from native "
                f"tool_calls: {e}"
            )
            return content

        if not xml:
            return content

        if content and content.strip():
            return f"{content}\n{xml}"
        return xml

    def _finalize_stream_output(
        self,
        handler: "_StreamThinkingHandler",
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]],
    ) -> str:
        """
        Returns the accumulated streaming output. When the model produced only
        reasoning while thinking was deactivated (e.g. deepseek-reasoner with
        think=False), the visible content chunk stream is empty; in that case
        the captured reasoning is surfaced as a CHUNK so the turn never dies
        silently.
        """
        output = handler.flush()
        if output and output.strip():
            return output

        reasoning = handler.reasoning_snapshot()
        if reasoning and reasoning.strip():
            ASCIIColors.warning(
                "[LollmsBinding] Model produced reasoning-only output while "
                "thinking was deactivated. Surfacing reasoning to avoid an "
                "empty response. Enable think=True for proper thought streaming."
            )
            if streaming_callback:
                try:
                    streaming_callback(reasoning, MSG_TYPE.MSG_TYPE_CHUNK)
                except Exception:
                    pass
            return reasoning

        return output

    def _non_stream_fallback_for_streamed_tools(
        self,
        params: dict,
        is_thinking_deactivated: bool,
    ) -> Optional[Tuple[str, List[Any], Optional[str]]]:
        """
        Retry a streamed + tools round in NON-streaming mode.

        Some OpenAI-compatible proxies silently return an empty stream when a
        request mixes ``stream=true`` with a ``tools`` array. The symmetric
        non-streaming request frequently returns the answer — either as
        native ``tool_calls`` (the intended path) or as plain content (when
        the model chose not to invoke a tool, which is valid under
        ``tool_choice="auto"``).

        Returns ``(content, native_tool_calls, reasoning)`` on success, or
        ``None`` when the retry was rejected/raised and the caller must fall
        back to its own empty handling. Never raises.

        On failure the exception is recorded on ``self._last_fallback_error``
        so the caller can classify a KNOWN, actionable rejection (notably a
        context-window overflow) and surface it instead of silently returning
        an empty tool round — which would otherwise be mis-reported as a
        tool-calling misconfiguration.
        """
        retry_params = dict(params)
        retry_params["stream"] = False
        retry_params.pop("stream_options", None)

        try:
            completion = self.client.chat.completions.create(**retry_params)
            message_obj = completion.choices[0].message
            content = message_obj.content or ""
            native_calls = extract_native_tool_calls(message_obj)
            reasoning = extract_reasoning(message_obj)

            if is_thinking_deactivated:
                content = re.sub(
                    r'<(?:think|thinking)>[\s\S]*?</(?:think|thinking)>',
                    '', content, flags=re.IGNORECASE,
                ).strip()

            self._last_fallback_error = None
            return content, native_calls, reasoning
        except Exception as e:
            self._last_fallback_error = e
            ASCIIColors.warning(
                f"[LollmsBinding._non_stream_fallback_for_streamed_tools] "
                f"Retry rejected: {e}"
            )
            return None

    def _stream_fallback_non_streaming(
        self,
        params: dict,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]],
        is_thinking_deactivated: bool,
    ) -> Tuple[str, Dict[int, Dict[str, Any]]]:
        """
        Retry an identical request in streaming mode when its non-streaming
        twin produced no visible content. Some LoLLMS proxy deployments only
        populate streaming responses (verified against
        ``DeepSeekV4.1Flash`` behind vLLM). Returns
        ``(text, accumulated_tool_calls)``.
        """
        stream_params = dict(params)
        stream_params["stream"] = True
        stream_params.pop("stream_options", None)

        handler = _StreamThinkingHandler(
            streaming_callback, suppress_thinking=is_thinking_deactivated
        )
        accumulated: Dict[int, Dict[str, Any]] = {}
        completion = self.client.chat.completions.create(**stream_params)
        for chunk in completion:
            if self.is_cancelled():
                break
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = extract_reasoning(delta)
            content = getattr(delta, "content", "") or ""
            delta_tool_calls = getattr(delta, "tool_calls", None)
            if delta_tool_calls:
                accumulate_streamed_tool_deltas(accumulated, delta_tool_calls)
            if reasoning:
                if not handler.process_reasoning(reasoning):
                    break
                continue
            if content:
                if not handler.process_content(content):
                    break
        return self._finalize_stream_output(handler, streaming_callback), accumulated

    def _run_tool_loop(
        self,
        messages: List[Dict],
        *,
        n_predict: Optional[int],
        stream: Optional[bool],
        temperature: Optional[float],
        top_k: Optional[int],
        top_p: Optional[float],
        repeat_penalty: Optional[float],
        seed: Optional[int],
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]],
        think: Optional[bool],
        reasoning_effort: Optional[str],
        reasoning_summary: Optional[str],
        tools: Optional[List[Dict]],
        tool_choice: Optional[Union[str, Dict]],
        extra_kwargs: Dict[str, Any],
    ) -> Union[str, dict]:
        """
        Execute one chat round, and (when a callback returns a structured tool
        result) re-invoke the model with the tool outputs until either no more
        tool calls are requested, the callback returns ``False``, or the
        iteration cap (``MAX_TOOL_ROUNDS``) is reached.
        """
        conversation = list(messages)
        accumulated_outputs: List[str] = []
        last_output: Union[str, dict] = ""

        # Resolve the effective round budget: explicit ``max_tool_rounds``
        # kwarg > ambient ``tool_rounds_budget(...)`` contextvar > module
        # default (8). This is what lets a 50-round agentic budget flow
        # through the binding without every provider re-declaring it.
        effective_max_rounds = resolve_max_tool_rounds(
            extra_kwargs.get("max_tool_rounds")
        )

        for round_index in range(effective_max_rounds):
            result, tool_results = self._generate_one_round(
                conversation,
                n_predict=n_predict,
                stream=stream,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                streaming_callback=streaming_callback,
                think=think,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                tools=tools,
                tool_choice=tool_choice,
                extra_kwargs=extra_kwargs,
            )

            if isinstance(result, dict) and result.get("status") == "error":
                return result

            last_output = result
            if isinstance(result, str) and result:
                accumulated_outputs.append(result)

            if not tool_results:
                # When tools were requested but the round produced NO tool
                # results (callback never returned {"tool_results": [...]}),
                # there is nothing to continue: appending nothing and
                # re-sending the identical payload cannot make progress.
                # Every plausible cause (server missing --tool-call-parser,
                # tool-capable chat template not loaded, model family does
                # not emit wire tool_calls, reasoning-only response under
                # think=False) requires a SERVER-side fix surfaced by the
                # diagnostic at the end of this method. Bail NOW, on every
                # round, unconditionally. Re-iterating is pure latency/cost
                # waste: the model can never advance from a round that
                # emits neither content nor tool_calls.
                if tools:
                    if not isinstance(result, str) or not result.strip():
                        ASCIIColors.warning(
                            "[LollmsBinding] Tool round returned no content "
                            "and no tool_calls. Aborting tool loop — the "
                            "server must be configured to emit native "
                            "tool_calls (e.g. `--tool-call-parser <family>` "
                            "for vLLM)."
                        )
                break

            assistant_msg = getattr(self, "_last_assistant_tool_message", None)
            self._last_assistant_tool_message = None
            if not assistant_msg:
                ASCIIColors.warning(
                    "[LollmsBinding] Callback returned tool_results but no "
                    "assistant tool-call message was captured for this round. "
                    "Discarding the tool results and terminating the loop."
                )
                break

            requested_ids = {
                tc.get("id") for tc in assistant_msg.get("tool_calls", []) if tc.get("id")
            }
            matched = [r for r in tool_results if r.get("tool_call_id") in requested_ids]
            if not matched:
                ASCIIColors.warning(
                    "[LollmsBinding] All provided tool_results had tool_call_id "
                    "values that did not match any tool_calls in the previous "
                    "assistant turn. Terminating the loop."
                )
                break
            if len(matched) != len(tool_results):
                ASCIIColors.warning(
                    f"[LollmsBinding] Dropped {len(tool_results) - len(matched)} "
                    f"tool_results with unmatched tool_call_id."
                )

            conversation.append(assistant_msg)
            conversation.extend(build_tool_result_messages(matched))
        else:
            ASCIIColors.warning(
                f"[LollmsBinding] Tool-call loop reached the effective round "
                f"budget ({effective_max_rounds}); returning last partial "
                f"result. Pass a larger `max_tool_rounds` kwarg or set the "
                f"ambient `tool_rounds_budget(...)` context to raise it."
            )

        if len(accumulated_outputs) > 1:
            return "\n".join(accumulated_outputs)
        if accumulated_outputs:
            return accumulated_outputs[-1]

        # ── Empty-answer recovery ────────────────────────────────────────
        # A reasoning-only model under think=False can emit ONLY reasoning,
        # which the server's agentic loop suppresses — leaving an empty
        # visible answer. The LoLLMS backend then returns HTTP 500 with a
        # "[OpenAIBinding] Tool loop completed with an EMPTY final answer ..."
        # body (see the [LollmsBinding] "Server returned 500" error). That
        # 500 is a KNOWN, RECOVERABLE condition — not a transient fault.
        # Recover gracefully here:
        #   1. Retry ONCE with think=True — this surfaces the reasoning the
        #      server was suppressing and almost always yields real content
        #      or a genuine tool call.
        #   2. If the retry is also empty, return a legible placeholder
        #      string instead of an error dict so the agentic loop can close
        #      the turn cleanly (never a raw empty string, never a 500).
        if isinstance(last_output, str) and not last_output.strip():
            ASCIIColors.warning(
                "[LollmsBinding._run_tool_loop] Empty final answer detected "
                "(no content, no reasoning, no tool_calls). Retrying once "
                "with think=True to recover reasoning-only output."
            )
            retry_result, _ = self._generate_one_round(
                conversation,
                n_predict=n_predict,
                stream=stream,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                streaming_callback=streaming_callback,
                think=True,
                reasoning_effort=reasoning_effort or "medium",
                reasoning_summary=reasoning_summary,
                tools=tools,
                tool_choice=tool_choice,
                extra_kwargs=extra_kwargs,
            )
            if isinstance(retry_result, str) and retry_result.strip():
                ASCIIColors.warning(
                    "[LollmsBinding._run_tool_loop] Empty answer recovered "
                    "by retry with think=True."
                )
                return retry_result
            if isinstance(retry_result, dict) and not (
                isinstance(retry_result, dict) and retry_result.get("status") == "error"
            ):
                return retry_result
            ASCIIColors.warning(
                "[LollmsBinding._run_tool_loop] Empty answer persisted after "
                "think=True retry. Returning a graceful placeholder instead "
                "of a fatal error."
            )
            return (
                "[The model produced an empty response across retries — no "
                "content, no reasoning, and no tool_calls were emitted. "
                "Common causes: (1) a reasoning-only model under think=False "
                "(DeepSeek V4.1/R1, QwQ, o-series) — retry with think=True; "
                "(2) a server without native tool-call support for the "
                "selected model (vLLM: `--enable-auto-tool-choice "
                "--tool-call-parser <family>`; llama.cpp/Ollama: a "
                "tool-exposing chat template); (3) a prompt truncated below "
                "the reasoning budget — raise n_predict. This is NOT a client "
                "payload error; the model simply returned no visible output.]"
            )
        return last_output

    def _generate_one_round(
        self,
        conversation: List[Dict],
        *,
        n_predict: Optional[int],
        stream: Optional[bool],
        temperature: Optional[float],
        top_k: Optional[int],
        top_p: Optional[float],
        repeat_penalty: Optional[float],
        seed: Optional[int],
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]],
        think: Optional[bool],
        reasoning_effort: Optional[str],
        reasoning_summary: Optional[str],
        tools: Optional[List[Dict]],
        tool_choice: Optional[Union[str, Dict]],
        extra_kwargs: Dict[str, Any],
    ) -> Tuple[Union[str, dict], Optional[List[Dict[str, str]]]]:
        """
        Single round of the tool loop. Sends the conversation to
        /v1/chat/completions (with or without tools), parses the response
        (streaming or not), translates any DSML blocks or native tool_calls
        to Lollms ``<tool>`` XML, forwards to the callback, and returns
        ``(output, tool_results)`` where ``tool_results`` is ``None`` unless
        the callback opted into the structured contract.
        """
        _ROLE_MAP = {
            "system": "system", "developer": "developer", "user": "user",
            "assistant": "assistant", "tool": "tool", "function": "function",
            "admin": "system", "root": "system", "manager": "system",
            "supervisor": "system", "controller": "system", "orchestrator": "system",
            "planner": "system", "critic": "assistant", "refiner": "assistant",
            "reviewer": "assistant", "validator": "assistant", "executor": "assistant",
            "worker": "assistant", "agent": "assistant", "bot": "assistant",
            "ai": "assistant", "human": "user", "guest": "user",
            "client": "user", "customer": "user", "operator": "user",
        }

        def normalize_message(msg: Dict) -> Dict:
            raw_role = msg.get("role", "user") or "user"
            role = _ROLE_MAP.get(raw_role.lower(), "user")
            content = msg.get("content", "")
            text_parts: List[str] = []
            images: List[str] = []
            videos: List[str] = []

            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif item.get("type") in ("input_image", "image_url"):
                        val = item.get("image_url")
                        if isinstance(val, dict):
                            val = val.get("url") or val.get("base64")
                        if isinstance(val, str) and val:
                            images.append(val)
                    elif item.get("type") in ("video_url", "video", "input_video"):
                        val = item.get("video_url") or item.get("video")
                        if isinstance(val, dict):
                            val = val.get("url") or val.get("base64")
                        if isinstance(val, str) and val:
                            videos.append(val)

            if "images" in msg and msg["images"]:
                images.extend(msg["images"])
            if "videos" in msg and msg["videos"]:
                videos.extend(msg["videos"])

            text_content = "\n".join(p for p in text_parts if p.strip())

            # OpenAI native tool wire state preservation
            if role == "assistant" and msg.get("tool_calls"):
                return {
                    "role": "assistant",
                    "content": text_content if text_content else None,
                    "tool_calls": msg["tool_calls"],
                }
            if role == "tool":
                tool_entry: Dict[str, Any] = {"role": "tool", "content": text_content}
                if msg.get("tool_call_id"):
                    tool_entry["tool_call_id"] = msg["tool_call_id"]
                if msg.get("name"):
                    tool_entry["name"] = msg["name"]
                return tool_entry

            if not images and not videos:
                return {"role": role, "content": text_content}

            openai_content: List[Dict[str, Any]] = []
            if text_content:
                openai_content.append({"type": "text", "text": text_content})
            for img in images:
                openai_content.append(normalize_image_input(img, glm_format=self.glm_image_embedding))
            for vid in videos:
                openai_content.append(normalize_video_input(vid))
            return {"role": role, "content": openai_content}

        openai_messages = [normalize_message(m) for m in conversation]
        openai_messages = _sanitize_system_images(openai_messages)

        # Sanitize caller-provided tools (drop stray UUID ids, force strict=False
        # for NIM compatibility, and neutralize the placeholder name).
        sanitized_tools: Optional[List[Dict]] = None
        if tools and isinstance(tools, list):
            sanitized_tools = []
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                if "id" in tool and len(str(tool["id"])) == 36 and "-" in str(tool["id"]):
                    tool.pop("id", None)
                if "function" in tool and isinstance(tool["function"], dict):
                    func_def = tool["function"]
                    func_def.setdefault("strict", False)
                    name = func_def.get("name")
                    if isinstance(name, str):
                        func_def["name"] = name.replace(
                            _NIM_FUNCTION_NAME_PLACEHOLDER, "lcp_tool"
                        )
                sanitized_tools.append(tool)

        # Resolve thinking
        if think is True:
            effort = self.get_effective_reasoning_effort(think=True, reasoning_effort=reasoning_effort)
            if effort is None or str(effort).strip().lower() in ("none", "off", "disabled", "false", "0", ""):
                is_thinking_deactivated = True
                effort = None
            else:
                is_thinking_deactivated = False
        else:
            is_thinking_deactivated = True
            effort = None

        params: Dict[str, Any] = {
            "model": self.model_name,
            "messages": openai_messages,
            "max_tokens": n_predict,
            "n": 1,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": repeat_penalty,
            "stream": stream,
        }
        if seed is not None:
            params["seed"] = seed

        if sanitized_tools:
            params["tools"] = sanitized_tools
            params["tool_choice"] = tool_choice if tool_choice is not None else "auto"

        if extra_kwargs.get("extra_body") and isinstance(extra_kwargs["extra_body"], dict):
            params.setdefault("extra_body", {}).update(extra_kwargs["extra_body"])

        # Declare vision capability on the wire when the profile asserts it.
        # Some LoLLMs / OpenAI-compatible servers resolve per-model capability
        # from their own registry ("text-only family" match) and ignore the
        # client profile — an explicit per-request hint is the only lever a
        # client has. Compliant servers silently ignore unknown extra_body
        # fields, so this is a free shot at overriding a stale server-side
        # classification (e.g. a brand-new DeepSeek-VL variant the server
        # still buckets under its text-only family).
        if getattr(self, "vision_enabled", False):
            _eb = params.setdefault("extra_body", {})
            _eb.setdefault("vision_enabled", True)

        if self.check_is_vllm():
            extra_body = params.setdefault("extra_body", {})
            effective_top_k = top_k if top_k is not None else extra_kwargs.get("top_k")
            if effective_top_k is not None:
                extra_body.setdefault("top_k", effective_top_k)
            if repeat_penalty is not None:
                extra_body.setdefault("repetition_penalty", repeat_penalty)
            if extra_kwargs.get("min_tokens") is not None:
                extra_body.setdefault("min_tokens", extra_kwargs["min_tokens"])

        params = {k: v for k, v in params.items() if v is not None}

        self._apply_thinking_params(params, effort, is_thinking_deactivated)
        if reasoning_summary and reasoning_summary != "auto" and not is_thinking_deactivated:
            params.setdefault("extra_body", {})["reasoning_summary"] = reasoning_summary

        output = ""
        tool_results: Optional[List[Dict[str, str]]] = None

        # ── Single attempt (no double-create) ─────────────────────────────
        # The request is issued exactly ONCE. If the caller's thinking
        # configuration is rejected by the server we retry once without
        # reasoning params — never more. Earlier revisions issued two
        # back-to-back ``create(**params)`` calls (one whose generator was
        # discarded and one whose generator was drained), wasting one full
        # HTTP round-trip per tool round and inflating payload traces.
        last_err_dict: Optional[dict] = None
        accumulated_any = False

        try:
            try:
                completion = self.client.chat.completions.create(**params)
            except Exception as ex:
                trace_exception(ex)
                # Surface the server's actual error body — a bare traceback
                # hides the 400 reason (e.g. malformed multimodal payload).
                _err_body = getattr(ex, "body", None)
                _err_text = str(ex)
                _err_lower = (_err_text + " " + str(_err_body)).lower()
                ASCIIColors.warning(
                    f"[LollmsBinding._generate_one_round] Model call failed "
                    f"({type(ex).__name__}): {_err_text}"
                )
                if _err_body is not None:
                    ASCIIColors.warning(
                        f"[LollmsBinding._generate_one_round] Server error body: {_err_body}"
                    )

                # Does this payload carry image/video content blocks?
                _has_media = any(
                    isinstance(m, dict) and isinstance(m.get("content"), list) and any(
                        isinstance(p, dict) and p.get("type") in (
                            "image_url", "input_image", "video_url", "input_video", "video",
                        )
                        for p in m["content"]
                    )
                    for m in openai_messages
                )
                _media_rejected = isinstance(ex, openai.BadRequestError) and (
                    _has_media
                    or any(k in _err_lower for k in (
                        "image", "vision", "multimodal", "media",
                        "content type", "content_type", "unsupported content",
                    ))
                )

                if (
                    isinstance(ex, openai.NotFoundError)
                    and "Function" in str(ex)
                    and "Not found for account" in str(ex)
                ):
                    ASCIIColors.warning(
                        "[NIM Strict Validation] Intercepted 404 Function Not Found. "
                        "Retrying without tools array."
                    )
                    params.pop("tools", None)
                    params.pop("tool_choice", None)
                    completion = self.client.chat.completions.create(**params)
                elif _media_rejected:
                    # The remote endpoint rejected a MULTIMODAL payload. The
                    # profile may well be vision-capable (e.g. DeepSeekV4.1Flash
                    # with vision_enabled=True) — the most common server-side
                    # causes are (a) an order-sensitive VL chat template that
                    # wants the image block BEFORE the text, and (b) a template
                    # that forbids combining image parts with `tools`.
                    #
                    # Hardening ladder (each step re-issues ONE request, so at
                    # most three attempts total):
                    #   1. Reorder media inside each content array (image-first
                    #      when glm_image_embedding is off, text-first when on)
                    #      — fixes order-sensitive templates.
                    #   2. If tools were sent, retry with the tools dropped —
                    #      fixes templates that reject tools+image together.
                    #   3. As a LAST resort strip media to text-only so the
                    #      agent keeps working — with a loud warning that the
                    #      server, not the client, rejected a vision payload.
                    def _reorder_media(
                        msgs: List[Dict[str, Any]], image_first: bool
                    ) -> List[Dict[str, Any]]:
                        out: List[Dict[str, Any]] = []
                        for m in msgs:
                            if not isinstance(m, dict):
                                out.append(m)
                                continue
                            c = m.get("content")
                            if not isinstance(c, list):
                                out.append(m)
                                continue
                            texts = [
                                p for p in c
                                if isinstance(p, dict) and p.get("type") == "text"
                            ]
                            media = [
                                p for p in c
                                if isinstance(p, dict) and p.get("type") not in (None, "text")
                            ]
                            if not media:
                                out.append(m)
                                continue
                            nm = dict(m)
                            nm["content"] = (media + texts) if image_first else (texts + media)
                            out.append(nm)
                        return out

                    # A definitive capability verdict from the server (the model
                    # simply cannot take images) is NOT a payload-shape problem:
                    # reordering blocks or dropping tools cannot fix it. Detect it
                    # and skip straight to the text-only fallback — avoids 3 futile
                    # calls and a misleading "declared vision-capable" note.
                    _capability_rejected = any(k in _err_lower for k in (
                        "not vision-capable", "not vision capable",
                        "text-only family", "text only family",
                        "does not support image", "does not support vision",
                        "doesn't support images", "model is text-only",
                        "no vision support",
                    ))

                    # The client profile may assert vision support even though
                    # the server's own registry classified the model text-only
                    # (e.g. a brand-new DeepSeek-VL variant the server still
                    # buckets under its "DeepSeek-text" family). When the user
                    # explicitly declared ``vision_enabled=True`` on the profile
                    # we must TRUST that assertion: run the full hardening ladder
                    # (reorder → drop tools → media-as-URI text) before conceding
                    # and silently stripping the image. Only a client that did
                    # NOT declare vision falls straight through to the text-only
                    # fallback on a server capability verdict.
                    _client_declares_vision = bool(getattr(self, "vision_enabled", False))
                    _fast_reject = _capability_rejected and not _client_declares_vision
                    if _capability_rejected and _client_declares_vision:
                        ASCIIColors.warning(
                            "[LollmsBinding._generate_one_round] The server "
                            "classified this model as text-only, but the client "
                            "profile declares vision_enabled=True. Honouring the "
                            "client declaration and trying the full multimodal "
                            "hardening ladder (reorder → drop tools → media-as-URI)."
                        )

                    _retry_ok = False
                    #  Step 1: reorder media (toggle the text/media order) 
                    try:
                        if _fast_reject:
                            raise RuntimeError("server rejected model as non-vision")
                        _reordered = _reorder_media(
                            params.get("messages", []),
                            image_first=not self.glm_image_embedding,
                        )
                        ASCIIColors.warning(
                            "[LollmsBinding._generate_one_round] Server rejected "
                            "the multimodal payload; retrying with the media "
                            "block reordered "
                            f"({'image-first' if not self.glm_image_embedding else 'text-first'})."
                        )
                        completion = self.client.chat.completions.create(
                            **{**params, "messages": _reordered}
                        )
                        _retry_ok = True
                    except Exception as _order_ex:
                        _order_lower = str(_order_ex).lower()

                        #  Step 2: image+tools incompatibility → drop tools 
                        if params.get("tools") and _has_media and not _fast_reject:
                            try:
                                ASCIIColors.warning(
                                    "[LollmsBinding._generate_one_round] Reordered "
                                    "media retry also failed; retrying WITHOUT the "
                                    "tools array (some VL chat templates forbid "
                                    "tools + image together)."
                                )
                                _no_tools_params = dict(params)
                                _no_tools_params.pop("tools", None)
                                _no_tools_params.pop("tool_choice", None)
                                completion = self.client.chat.completions.create(
                                    **_no_tools_params
                                )
                                _retry_ok = True
                            except Exception as _nt_ex:
                                _order_lower = str(_nt_ex).lower()

                        #  Step 3: last resort — strip media to text-only 
                        if not _retry_ok:
                            _stripped_messages: List[Dict[str, Any]] = []
                            _dropped_media = 0
                            for _m in params.get("messages", []):
                                if not isinstance(_m, dict):
                                    _stripped_messages.append(_m)
                                    continue
                                _c = _m.get("content")
                                if isinstance(_c, list):
                                    _texts = [
                                        p.get("text", "") for p in _c
                                        if isinstance(p, dict) and p.get("type") == "text"
                                    ]
                                    _media_here = sum(
                                        1 for p in _c
                                        if isinstance(p, dict) and p.get("type") in (
                                            "image_url", "input_image",
                                            "video_url", "input_video", "video",
                                        )
                                    )
                                    _dropped_media += _media_here
                                    _joined = "\n".join(t for t in _texts if t and t.strip())
                                    if _media_here:
                                        if _capability_rejected:
                                            _note = (
                                                f"[{_media_here} media attachment(s) omitted — "
                                                f"the SERVER reports this model is text-only / "
                                                f"not vision-capable. If the model does support "
                                                f"vision, declare it as vision-capable in the "
                                                f"server's model profile/registry — the client "
                                                f"already sent a valid multimodal payload"
                                                + (
                                                    " and tried the full hardening ladder "
                                                    "(media reorder → drop tools → media-as-URI)."
                                                    if _client_declares_vision else "."
                                                )
                                                + "]"
                                            )
                                        else:
                                            _note = (
                                                f"[{_media_here} media attachment(s) omitted — "
                                                f"the server rejected the image payload. The "
                                                f"likely cause is a SERVER-side multimodal "
                                                f"misconfig (chat template / multimodal launch "
                                                f"flag), not the client.]"
                                            )
                                        _joined = (_joined + "\n" + _note) if _joined else _note
                                    _new_m = dict(_m)
                                    _new_m["content"] = _joined
                                    _stripped_messages.append(_new_m)
                                else:
                                    _stripped_messages.append(_m)
                            if _dropped_media:
                                if _capability_rejected:
                                    _ladder_note = (
                                        " (the client profile asserts vision_enabled=True "
                                        "and the full hardening ladder was tried)"
                                        if _client_declares_vision else ""
                                    )
                                    ASCIIColors.warning(
                                        f"[LollmsBinding._generate_one_round] The "
                                        f"SERVER reports this model is NOT vision-"
                                        f"capable — falling back to TEXT-ONLY "
                                        f"(dropped {_dropped_media} media block(s))"
                                        f"{_ladder_note}. "
                                        f"If the model DOES support vision, declare "
                                        f"it as vision-capable in the server's model "
                                        f"profile/registry (the client payload is "
                                        f"valid). Server error body was: "
                                        f"{(_err_body if _err_body is not None else _err_text)}"
                                    )
                                else:
                                    ASCIIColors.warning(
                                        f"[LollmsBinding._generate_one_round] Server "
                                        f"still rejected the multimodal payload after "
                                        f"reorder/tools retries; falling back to "
                                        f"TEXT-ONLY (dropped {_dropped_media} media "
                                        f"block(s)). Check the SERVER's multimodal "
                                        f"configuration (chat template, vLLM "
                                        f"`--limit-mm-per-prompt`, or tools+image "
                                        f"template support)."
                                    )
                                params["messages"] = _stripped_messages
                            else:
                                if "max_tokens" in params:
                                    params["max_completion_tokens"] = params.pop("max_tokens")
                                params.pop("top_p", None)
                                params.pop("frequency_penalty", None)
                                params.pop("presence_penalty", None)
                                params.pop("reasoning_effort", None)
                            completion = self.client.chat.completions.create(**params)
                else:
                    if "max_tokens" in params:
                        params["max_completion_tokens"] = params.pop("max_tokens")
                    params.pop("top_p", None)
                    params.pop("frequency_penalty", None)
                    params.pop("presence_penalty", None)
                    params.pop("reasoning_effort", None)
                    if "extra_body" in params and isinstance(params["extra_body"], dict):
                        params["extra_body"].pop("chat_template_kwargs", None)
                        params["extra_body"].pop("reasoning_effort", None)
                        params["extra_body"].pop("thinking", None)
                        if not params["extra_body"]:
                            params.pop("extra_body", None)
                    if effort is None or is_thinking_deactivated:
                        params["temperature"] = 1
                    completion = self.client.chat.completions.create(**params)

            attempt_deactivated = is_thinking_deactivated
            attempt_eff = effort

            if stream:
                    handler = _StreamThinkingHandler(
                        streaming_callback, suppress_thinking=attempt_deactivated
                    )
                    accumulated: Dict[int, Dict[str, Any]] = {}
                    # ── Stream-drain guard (empty-tools APIError) ────────────
                    # The OpenAI SDK raises ``APIError("Model returned an
                    # empty response with tools enabled...")`` from the
                    # streaming iterator itself (during the drain), NOT from
                    # ``create()``. Left unguarded it bubbles to the outer
                    # ``except Exception`` and returns a fatal error dict —
                    # even though a plain non-streaming retry of the exact
                    # same payload frequently succeeds. Catch it HERE so the
                    # non-stream fallback ladder at the bottom of this block
                    # can recover (native tool_calls, plain content, or
                    # reasoning-only) instead of aborting the whole turn.
                    stream_drain_error: Optional[Exception] = None
                    try:
                        for chunk in completion:
                            if self.is_cancelled():
                                break
                            if not chunk.choices:
                                continue
                            delta = chunk.choices[0].delta
                            reasoning = extract_reasoning(delta)
                            content = getattr(delta, "content", "") or ""
                            delta_tool_calls = getattr(delta, "tool_calls", None)
                            if delta_tool_calls:
                                accumulate_streamed_tool_deltas(accumulated, delta_tool_calls)
                            if reasoning:
                                if not handler.process_reasoning(reasoning):
                                    break
                                continue
                            if content:
                                if not handler.process_content(content):
                                    break
                    except Exception as _drain_ex:
                        # Only the "empty response with tools enabled" family
                        # is a server-side condition we can recover from by
                        # re-issuing the request non-streamed. Any other drain
                        # error (network, auth, rate limit) must still bubble.
                        _drain_lower = str(_drain_ex).lower()
                        _is_empty_tools = (
                            isinstance(_drain_ex, openai.APIError)
                            and "empty response" in _drain_lower
                            and "tools" in _drain_lower
                        )
                        if _is_empty_tools:
                            ASCIIColors.warning(
                                "[LollmsBinding._generate_one_round] Server "
                                "raised an empty-response APIError while "
                                "draining a streamed+tools round "
                                f"({type(_drain_ex).__name__}: {_drain_ex}). "
                                "This is a SERVER-side condition (the model "
                                "did not emit tool_calls in the stream). "
                                "Attempting the non-streaming recovery ladder."
                            )
                            stream_drain_error = _drain_ex
                        else:
                            raise

                    if sanitized_tools and not accumulated and not handler.output.strip():
                        try:
                            retry_fallback = self._non_stream_fallback_for_streamed_tools(
                                params, attempt_deactivated
                            )
                        except Exception as fb_err:
                            ASCIIColors.warning(
                                f"[LollmsBinding._generate_one_round] Streamed-tool "
                                f"non-stream retry failed: {fb_err}"
                            )
                            retry_fallback = None

                        # ── Surface an actionable retry rejection ────────
                        # The retry helper returns ``None`` and records the
                        # exception on ``_last_fallback_error``. When that
                        # rejection is a KNOWN, remediable condition — most
                        # importantly a CONTEXT-WINDOW OVERFLOW (e.g. "maximum
                        # context length is 256000 ... prompt contains 286373
                        # input tokens") — return a structured error dict with
                        # the remediation hint. Without this the round falls
                        # through to ``("", None)`` and the tool loop prints a
                        # misleading "the server must be configured to emit
                        # native tool_calls" diagnostic for what is really an
                        # oversized prompt.
                        _fb_err_obj = getattr(self, "_last_fallback_error", None)
                        if retry_fallback is None and _fb_err_obj is not None:
                            _fb_hint = self._classify_tool_server_error(_fb_err_obj)
                            if _fb_hint:
                                _fb_lower = str(_fb_err_obj).lower()
                                if any(
                                    _k in _fb_lower for _k in (
                                        "maximum context length",
                                        "context_length_exceeded",
                                        "input_tokens",
                                        "too many tokens",
                                        "token limit",
                                    )
                                ):
                                    err_msg = (
                                        "The request exceeded the model's "
                                        f"context window: {_fb_err_obj}\n\n"
                                        f"{_fb_hint}"
                                    )
                                    ASCIIColors.warning(
                                        "[LollmsBinding._generate_one_round] "
                                        "Streamed+tools round rejected due to "
                                        "context overflow; surfacing an "
                                        "actionable error instead of an empty "
                                        "tool round."
                                    )
                                    if streaming_callback:
                                        emit_callback_safe(
                                            streaming_callback, err_msg,
                                            MSG_TYPE.MSG_TYPE_EXCEPTION, {},
                                        )
                                    return {
                                        "status": "error",
                                        "message": err_msg,
                                        "server_body": getattr(
                                            _fb_err_obj, "body", None
                                        ),
                                    }, None

                        if retry_fallback is not None:
                            (retry_content, retry_native_calls,
                             retry_reasoning) = retry_fallback

                            # ── 1. Native tool_calls returned non-streamed ──
                            # Promote to the standard native-tool-call path
                            # so the round emits <tool> XML through the
                            # documented callback lifecycle.
                            if retry_native_calls:
                                output = retry_content or ""
                                native_tool_calls = retry_native_calls
                                self._last_assistant_tool_message = {
                                    "role": "assistant",
                                    "content": retry_content or None,
                                    "tool_calls": _wire_shape(native_tool_calls),
                                }
                                native_payloads: List[Tuple[str, str, str]] = []
                                for tc in native_tool_calls:
                                    if isinstance(tc, dict):
                                        fn = tc.get("function") or {}
                                        name = fn.get("name", "") or ""
                                        raw_args = fn.get("arguments", "") or ""
                                        tc_id = tc.get("id") or f"call_{len(native_payloads)}"
                                    else:
                                        name = getattr(getattr(tc, "function", None), "name", "") or ""
                                        raw_args = getattr(getattr(tc, "function", None), "arguments", "") or ""
                                        tc_id = getattr(tc, "id", None) or f"call_{len(native_payloads)}"
                                    if not name:
                                        continue
                                    try:
                                        tool_args = json.loads(raw_args) if raw_args else {}
                                    except (json.JSONDecodeError, TypeError):
                                        tool_args = {"raw": raw_args}
                                    xml = build_tool_call_xml(name, tool_args)
                                    native_payloads.append((tc_id, name, xml))

                                collected: List[Dict[str, str]] = []
                                for tc_id, tc_name, tc_xml in native_payloads:
                                    cb_continue_call = True
                                    cb_payload_call: Optional[List[Dict[str, str]]] = None
                                    if streaming_callback:
                                        cb_result = emit_callback_safe(
                                            streaming_callback, tc_xml,
                                            MSG_TYPE.MSG_TYPE_CHUNK,
                                            {"tool_call_id": tc_id, "tool_name": tc_name},
                                        )
                                        cb_continue_call, cb_payload_call = normalize_callback_result(cb_result)
                                    if cb_continue_call:
                                        if output:
                                            output += "\n" + tc_xml
                                        else:
                                            output = tc_xml
                                    if cb_payload_call:
                                        collected.extend(cb_payload_call)
                                    if not cb_continue_call:
                                        break
                                if collected:
                                    tool_results = collected
                                ASCIIColors.warning(
                                    "[LollmsBinding._generate_one_round] Streamed "
                                    "tool round was empty; non-streaming retry "
                                    "produced native tool_calls."
                                )
                                return output, tool_results

                            # ── 2. Plain content returned non-streamed ──
                            # The model answered without tools (perfectly
                            # valid — the tool_choice is "auto"). Accept it.
                            if retry_content and retry_content.strip():
                                ASCIIColors.warning(
                                    "[LollmsBinding._generate_one_round] Streamed "
                                    "tool round was empty; non-streaming retry "
                                    "produced plain content (no tool_calls)."
                                )
                                output = retry_content
                                return output, tool_results

                            # ── 3. Reasoning-only non-stream rescue ──
                            if retry_reasoning and retry_reasoning.strip():
                                # Reasoning-only with tools requested cannot
                                # advance the loop; the diagnostic is far more
                                # actionable than a silently-mangled turn.
                                ASCIIColors.warning(
                                    "[LollmsBinding._generate_one_round] Streamed "
                                    "tool round was empty AND non-streaming "
                                    "retry produced reasoning only (no tool_calls). "
                                    "Bailing out of the tool round."
                                )

                        # ── 4. Last-resort: stream WITHOUT tools ─────────────
                        # Some servers refuse ONLY the (stream=true + tools)
                        # combination, while stream=true without tools works.
                        # When the non-streaming retry also came back empty, do
                        # one streamed retry with the tools array dropped so the
                        # agent still gets the model's plain answer this round.
                        # No tool_calls can come back here — the caller's tool
                        # loop sees ("", None)-equivalent content and closes.
                        if not accumulated and not handler.output.strip():
                            try:
                                _nt_params = dict(params)
                                _nt_params.pop("tools", None)
                                _nt_params.pop("tool_choice", None)
                                _nt_stream = self.client.chat.completions.create(
                                    **_nt_params
                                )
                                _nt_handler = _StreamThinkingHandler(
                                    streaming_callback,
                                    suppress_thinking=attempt_deactivated,
                                )
                                for _chunk in _nt_stream:
                                    if self.is_cancelled():
                                        break
                                    if not _chunk.choices:
                                        continue
                                    _d = _chunk.choices[0].delta
                                    _r = extract_reasoning(_d)
                                    _c = getattr(_d, "content", "") or ""
                                    if _r:
                                        if not _nt_handler.process_reasoning(_r):
                                            break
                                        continue
                                    if _c:
                                        if not _nt_handler.process_content(_c):
                                            break
                                _nt_text = self._finalize_stream_output(
                                    _nt_handler, streaming_callback
                                )
                                if _nt_text.strip():
                                    ASCIIColors.warning(
                                        "[LollmsBinding._generate_one_round] "
                                        "Streamed+tools round was rejected; a "
                                        "streamed retry WITHOUT tools produced "
                                        "plain content. Accepting it (no tool "
                                        "calls this round)."
                                    )
                                    return _nt_text, None
                            except Exception as _nt_err:
                                ASCIIColors.warning(
                                    "[LollmsBinding._generate_one_round] "
                                    "Toolless streamed retry failed: "
                                    f"{_nt_err}"
                                )

                        return "", None

                    output = self._finalize_stream_output(handler, streaming_callback)

                    if accumulated:
                        accumulated_any = True
                        self._last_assistant_tool_message = build_assistant_tool_calls_message(output, accumulated)
                        collected: List[Dict[str, str]] = []
                        for tc_id, tc_name, tc_xml in build_tool_call_callback_payloads(accumulated):
                            cb_continue_call = True
                            cb_payload_call: Optional[List[Dict[str, str]]] = None
                            if streaming_callback:
                                cb_result = emit_callback_safe(
                                    streaming_callback,
                                    tc_xml,
                                    MSG_TYPE.MSG_TYPE_CHUNK,
                                    {"tool_call_id": tc_id, "tool_name": tc_name},
                                )
                                cb_continue_call, cb_payload_call = normalize_callback_result(cb_result)
                            if cb_continue_call:
                                if output and tc_xml not in output:
                                    output += "\n" + tc_xml
                                elif not output:
                                    output = tc_xml
                            if cb_payload_call:
                                collected.extend(cb_payload_call)
                            if not cb_continue_call:
                                break
                        if collected:
                            tool_results = collected
                        return output, tool_results

                    if output.strip():
                        return output, tool_results
                    # Empty streaming response. Retry ONCE with think=True to
                    # surface reasoning-only output before falling back to a
                    # graceful placeholder (never a fatal error dict — this is
                    # the client-side twin of the server's "EMPTY final answer"
                    # escalation that produces HTTP 500).
                    if sanitized_tools:
                        # Tools requested: bail with an empty string so the
                        # tool-loop diagnostic upstream is authoritative.
                        return "", None
                    ASCIIColors.warning(
                        "[LollmsBinding._generate_one_round] Empty plain-chat "
                        "stream. Retrying once in streaming with think=True."
                    )
                    try:
                        retry_params = {
                            "model": self.model_name,
                            "messages": list(openai_messages),
                            "n": 1,
                            "stream": True,
                        }
                        if n_predict is not None:
                            retry_params["max_tokens"] = n_predict
                        if temperature is not None:
                            retry_params["temperature"] = temperature
                        if top_p is not None:
                            retry_params["top_p"] = top_p
                        self._apply_thinking_params(
                            retry_params, reasoning_effort or "medium", False
                        )
                        retry_stream = self.client.chat.completions.create(
                            **retry_params
                        )
                        retry_handler = _StreamThinkingHandler(
                            streaming_callback, suppress_thinking=False
                        )
                        for chunk in retry_stream:
                            if self.is_cancelled():
                                break
                            if not chunk.choices:
                                continue
                            r_delta = chunk.choices[0].delta
                            r_reasoning = extract_reasoning(r_delta)
                            r_content = getattr(r_delta, "content", "") or ""
                            if r_reasoning:
                                if not retry_handler.process_reasoning(r_reasoning):
                                    break
                                continue
                            if r_content:
                                if not retry_handler.process_content(r_content):
                                    break
                        retry_text = self._finalize_stream_output(
                            retry_handler, streaming_callback
                        )
                        if retry_text.strip():
                            ASCIIColors.warning(
                                "[LollmsBinding._generate_one_round] Empty "
                                "plain-chat stream recovered by think=True retry."
                            )
                            return retry_text, None
                    except Exception as retry_err:
                        ASCIIColors.warning(
                            f"[LollmsBinding._generate_one_round] think=True "
                            f"stream retry failed: {retry_err}"
                        )
                    return (
                        "[The model returned an empty plain-chat response — "
                        "no content, no reasoning, and no tool_calls. Most "
                        "common cause: a reasoning-only model under think=False "
                        "(DeepSeek V4.1/R1, QwQ, o-series). Retry with "
                        "think=True, or raise n_predict if the response was "
                        "truncated mid-reasoning.]"
                    ), None

            else:
                message_obj = completion.choices[0].message
                reasoning = extract_reasoning(message_obj)
                content = message_obj.content or ""
                output = self.finalize_non_stream_output(
                    content, reasoning, attempt_deactivated
                )
                native_tool_calls = extract_native_tool_calls(message_obj)

                if not output.strip() and not native_tool_calls:
                    try:
                        fallback_text, fallback_acc = self._stream_fallback_non_streaming(
                            params, streaming_callback, attempt_deactivated
                        )
                        if fallback_text.strip():
                            ASCIIColors.warning(
                                "[LollmsBinding._generate_one_round] Non-streaming "
                                "round returned no content; streaming fallback "
                                "produced content."
                            )
                            output = fallback_text
                        if fallback_acc:
                            promoted: List[Dict[str, Any]] = []
                            for idx in sorted(fallback_acc.keys()):
                                tc = fallback_acc[idx]
                                name = (tc.get("name") or "").strip()
                                if not name:
                                    continue
                                tc_id = tc.get("id") or f"call_{idx}"
                                raw_args = tc.get("arguments") or ""
                                try:
                                    tool_args = json.loads(raw_args) if raw_args else {}
                                except (json.JSONDecodeError, TypeError):
                                    tool_args = {"raw": raw_args}
                                promoted.append(
                                    {
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(tool_args),
                                        },
                                    }
                                )
                            if promoted:
                                native_tool_calls = promoted
                    except Exception as fb_err:
                        ASCIIColors.warning(
                            f"[LollmsBinding._generate_one_round] Non-streaming "
                            f"fallback failed: {fb_err}"
                        )

                # When tools were requested but the round returned no
                # native tool_calls AND no visible content, do NOT accept
                # the reasoning rescue (or stream fallback) as a valid
                # answer. Re-issuing the identical payload cannot make
                # the model suddenly emit tool_calls; the diagnostic is
                # surfaced by _run_tool_loop. Bail now.
                if not native_tool_calls and not output.strip():
                    # Two disambiguation paths:
                    #   (a) tools WERE requested → the model did not emit
                    #       tool_calls; the tool loop's diagnostic covers it.
                    #       Return an empty string so the outer diagnostic is
                    #       the accurate one.
                    #   (b) tools were NOT requested → the model returned
                    #       nothing at all for a plain chat turn. Surface a
                    #       structured error dict NOW so the caller receives
                    #       an actionable "empty model response" message
                    #       instead of the misleading "tool loop completed
                    #       with an EMPTY final answer" diagnostic. See
                    #       _run_tool_loop for the reasoning-only / think=False
                    #       remediation hint.
                    if sanitized_tools:
                        return "", None
                    # Plain chat turn returned nothing. Recover gracefully
                    # instead of surfacing a fatal error dict: retry ONCE
                    # with think=True (surfaces the reasoning that a
                    # reasoning-only model was suppressing under think=False)
                    # and only then accept editorial emptiness. This mirrors
                    # the recovery performed in _run_tool_loop above and
                    # guarantees the [LollmsBinding] "Server returned 500"
                    # empty-answer escalation never fires for a plain chat.
                    ASCIIColors.warning(
                        "[LollmsBinding._generate_one_round] Empty plain-chat "
                        "answer (no content, no reasoning). Retrying once "
                        "with think=True."
                    )
                    try:
                        retry_params = dict(params)
                        retry_params["think"] = True
                    except Exception:
                        retry_params = params
                    # The retry is executed by the outer tool-loop caller when
                    # tools were requested; for plain chat we do it inline.
                    try:
                        retry_messages = list(openai_messages)
                        retry_params_rebuilt = {
                            "model": self.model_name,
                            "messages": retry_messages,
                            "n": 1,
                            "stream": False,
                        }
                        if n_predict is not None:
                            retry_params_rebuilt["max_tokens"] = n_predict
                        if temperature is not None:
                            retry_params_rebuilt["temperature"] = temperature
                        if top_p is not None:
                            retry_params_rebuilt["top_p"] = top_p
                        # Force reasoning ON — reasoning_effort is the
                        # portable signal honored by the server's agentic loop.
                        self._apply_thinking_params(
                            retry_params_rebuilt,
                            reasoning_effort or "medium",
                            False,
                        )
                        retry_completion = self.client.chat.completions.create(
                            **retry_params_rebuilt
                        )
                        retry_msg = retry_completion.choices[0].message
                        retry_reasoning = extract_reasoning(retry_msg)
                        retry_content = retry_msg.content or ""
                        retry_native_calls = extract_native_tool_calls(retry_msg)
                        retry_output = self.finalize_non_stream_output(
                            retry_content, retry_reasoning, False
                        )
                        if retry_output.strip() or retry_native_calls:
                            ASCIIColors.warning(
                                "[LollmsBinding._generate_one_round] Empty "
                                "plain-chat recovered by think=True retry."
                            )
                            output = retry_output
                            if retry_native_calls:
                                # Convert to the standard native tool-call path
                                # so the caller's tool loop sees them.
                                native_tool_calls = retry_native_calls
                                if not sanitized_tools:
                                    # No tools requested → accept content only.
                                    return output, None
                            else:
                                return output, None
                    except Exception as retry_err:
                        ASCIIColors.warning(
                            f"[LollmsBinding._generate_one_round] think=True "
                            f"retry failed: {retry_err}"
                        )
                    # Retry also produced nothing: close with a graceful
                    # placeholder rather than a fatal error dict.
                    return (
                        "[The model returned an empty plain-chat response — "
                        "no content, no reasoning, and no tool_calls. Most "
                        "common cause: a reasoning-only model under think=False "
                        "(DeepSeek V4.1/R1, QwQ, o-series). Retry with "
                        "think=True, or raise n_predict if the response was "
                        "truncated mid-reasoning.]"
                    ), None

                if native_tool_calls:
                    accumulated_any = True
                    self._last_assistant_tool_message = {
                        "role": "assistant",
                        "content": message_obj.content or None,
                        "tool_calls": _wire_shape(native_tool_calls),
                    }
                    native_payloads: List[Tuple[str, str, str]] = []
                    for tc in native_tool_calls:
                        if isinstance(tc, dict):
                            fn = tc.get("function") or {}
                            name = fn.get("name", "") or ""
                            raw_args = fn.get("arguments", "") or ""
                            tc_id = tc.get("id") or f"call_{len(native_payloads)}"
                        else:
                            name = getattr(getattr(tc, "function", None), "name", "") or ""
                            raw_args = getattr(getattr(tc, "function", None), "arguments", "") or ""
                            tc_id = getattr(tc, "id", None) or f"call_{len(native_payloads)}"
                        if not name:
                            continue
                        try:
                            tool_args = json.loads(raw_args) if raw_args else {}
                        except (json.JSONDecodeError, TypeError):
                            tool_args = {"raw": raw_args}
                        xml = build_tool_call_xml(name, tool_args)
                        native_payloads.append((tc_id, name, xml))

                    collected: List[Dict[str, str]] = []
                    for tc_id, tc_name, tc_xml in native_payloads:
                        cb_continue_call = True
                        cb_payload_call: Optional[List[Dict[str, str]]] = None
                        if streaming_callback:
                            cb_result = emit_callback_safe(
                                streaming_callback,
                                tc_xml,
                                MSG_TYPE.MSG_TYPE_CHUNK,
                                {"tool_call_id": tc_id, "tool_name": tc_name},
                            )
                            cb_continue_call, cb_payload_call = normalize_callback_result(cb_result)
                        if cb_continue_call:
                            if output:
                                output += "\n" + tc_xml
                            else:
                                output = tc_xml
                        if cb_payload_call:
                            collected.extend(cb_payload_call)
                        if not cb_continue_call:
                            break
                    if collected:
                        tool_results = collected
                    return output, tool_results

                if output.strip():
                    return output, tool_results
                # Empty: no further escalation options.

            if last_err_dict is not None and not accumulated_any:
                return last_err_dict, None

            if accumulated_any:
                return output, tool_results
            return "", None

        except Exception as e:
            trace_exception(e)
            err_msg = f"An error occurred with the OpenAI API: {e}"
            # vLLM rejects tool_choice="auto" with a 400 when launched
            # without --enable-auto-tool-choice / --tool-call-parser. Surface
            # the exact remediation instead of the generic message.
            hint = self._classify_tool_server_error(e)
            if hint:
                err_msg = f"{err_msg}\n\n{hint}"
            if streaming_callback:
                emit_callback_safe(streaming_callback, err_msg, MSG_TYPE.MSG_TYPE_EXCEPTION, {})
            return {"status": "error", "message": err_msg, "server_body": getattr(e, "body", None)}, None

        return output, tool_results

    def embed(self, text: str | list[str], normalize: bool = False, **kwargs) -> list:
        """
        Get embeddings for input text(s) using the OpenAI embeddings endpoint.
        Supports single strings or list of strings, with optional vector normalization.
        """
        embedding_model = kwargs.get("model", self.model_name)
        if not embedding_model or not embedding_model.startswith("text-embedding"):
            embedding_model = "text-embedding-3-small"

        is_single_input = isinstance(text, str)
        input_texts = [text] if is_single_input else text

        max_tokens_map = {
            "text-embedding-3-small": 8191,
            "text-embedding-3-large": 8191,
            "text-embedding-ada-002": 8191,
        }
        max_tokens = max_tokens_map.get(embedding_model, None)
        if max_tokens is not None:
            input_texts = [
                self.detokenize(self.tokenize(t)[:max_tokens]) for t in input_texts
            ]

        try:
            self._ensure_client()
            response = self.client.embeddings.create(model=embedding_model, input=input_texts)
            if not response.data:
                ASCIIColors.warning(f"OpenAI API returned no data for embedding (model: {embedding_model}).")
                return []

            embeddings = [item.embedding for item in response.data]
            if normalize:
                embeddings = [
                    [v / math.sqrt(sum(x * x for x in emb)) for v in emb]
                    for emb in embeddings
                ]
            return embeddings[0] if is_single_input else embeddings
        except Exception as e:
            ASCIIColors.error(f"Failed to generate embeddings using model '{embedding_model}': {e}")
            trace_exception(e)
            return []

    def transcribe_audio(self, audio_file_path: Union[str, Path], language: Optional[str] = None, prompt: Optional[str] = None, **kwargs) -> str:
        """
        Transcribe audio using OpenAI Whisper API endpoint with fallback to LoLLMS native STT.
        """
        p = Path(audio_file_path)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")

        try:
            self._ensure_client()
            with open(p, "rb") as f:
                res = self.client.audio.transcriptions.create(
                    model=kwargs.get("model", "whisper-1"),
                    file=f,
                    language=language,
                    prompt=prompt
                )
                return getattr(res, "text", str(res))
        except Exception as e:
            ASCIIColors.warning(f"[LollmsBinding] SDK audio transcription failed: {e}. Trying native endpoint.")

        url = f"{self.lollms_host_address}/audio/transcriptions"
        with open(p, "rb") as f:
            files = {"file": f}
            data = {}
            if language:
                data["language"] = language
            resp = requests.post(url, files=files, data=data, headers=self._lollms_headers(), timeout=300, verify=self.verify)
            resp.raise_for_status()
            return resp.json().get("text", "")

    def get_input_tokens_price(self, model_name: str | None = None) -> float:
        m = (model_name or self.model_name or "").lower()
        price_map = {
            "gpt-4o": 5e-6,
            "gpt-4o-mini": 1.5e-6,
            "gpt-3.5-turbo": 1.5e-6,
            "o1": 15e-6,
            "o3": 15e-6,
        }
        for key, price in price_map.items():
            if m.startswith(key):
                return price
        return 0.0

    def get_output_tokens_price(self, model_name: str | None = None) -> float:
        m = (model_name or self.model_name or "").lower()
        price_map = {
            "gpt-4o": 15e-6,
            "gpt-4o-mini": 6e-6,
            "gpt-3.5-turbo": 2e-6,
            "o1": 60e-6,
            "o3": 60e-6,
        }
        for key, price in price_map.items():
            if m.startswith(key):
                return price
        return 0.0

    def get_model_info(self) -> dict:
        return {
            "name": "lollms",
            "model_name": self.model_name,
            "host": self.host_address,
            "vision_enabled": self.vision_enabled,
            "video_enabled": self.video_enabled,
            "supported_reasoning_efforts": self.supported_reasoning_efforts,
        }
    def _extract_models_from_payload(self, payload: Any) -> List[str]:
        if not payload:
            return []

        items = []
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            if "data" in payload and isinstance(payload["data"], list):
                items = payload["data"]
            elif "models" in payload and isinstance(payload["models"], list):
                items = payload["models"]
            elif "model_names" in payload and isinstance(payload["model_names"], list):
                items = payload["model_names"]

        model_names = []
        for item in items:
            if isinstance(item, str):
                name = item.strip()
                if name:
                    model_names.append(name)
            elif isinstance(item, dict):
                name = item.get("id") or item.get("model_name") or item.get("name") or item.get("model")
                if name and isinstance(name, str):
                    model_names.append(name.strip())
            else:
                name = getattr(item, "id", None) or getattr(item, "model_name", None) or getattr(item, "name", None)
                if name and isinstance(name, str):
                    model_names.append(name.strip())

        return list(dict.fromkeys(model_names))

    def list_models(self) -> List[Dict]:
        known_context_lengths = {
            "gpt-4o": 128000, "gpt-4": 8192, "gpt-4-0613": 8192,
            "gpt-4-1106-preview": 128000, "gpt-4-0125-preview": 128000,
            "gpt-4-turbo": 128000, "gpt-3.5-turbo": 4096,
            "gpt-3.5-turbo-16k": 16000, "gpt-3.5-turbo-1106": 16385,
            "gpt-3.5-turbo-0125": 16385, "text-davinci-003": 4097,
            "text-davinci-002": 4097, "davinci": 2049, "curie": 2049,
            "babbage": 2049, "ada": 2049,
        }
        generation_prefixes = ("gpt-", "text-davinci", "davinci", "curie", "babbage", "ada")
        prompt_buffer = 500

        model_names: List[str] = []

        try:
            self._ensure_client()
            entries = self.client.models.list()
            model_names = self._extract_models_from_payload(entries.data if hasattr(entries, "data") else entries)
        except Exception as e:
            error_str = str(e).lower()
            if "certificate" in error_str or "ssl" in error_str:
                # TLS failure means the caller thinks SSL is disabled but the
                # OpenAI SDK client is not honoring it. Rebuild the client with
                # the current verify object and retry once before giving up.
                ASCIIColors.warning(
                    "[LollmsBinding] SDK models.list hit an SSL error "
                    f"(verify_ssl_certificate={self.verify_ssl_certificate}, "
                    f"_verify_obj={getattr(self, '_verify_obj', '<unset>')!r}). "
                    "Rebuilding client and retrying once."
                )
                try:
                    self._init_client()
                    entries = self.client.models.list()
                    model_names = self._extract_models_from_payload(
                        entries.data if hasattr(entries, "data") else entries
                    )
                except Exception as retry_exc:
                    trace_exception(retry_exc)
                    ASCIIColors.warning(
                        f"[LollmsBinding] SDK models.list retry failed: {retry_exc}. "
                        "Falling back to direct endpoints."
                    )
            else:
                trace_exception(e)
                ASCIIColors.warning(f"[LollmsBinding] SDK models.list failed: {e}. Falling back to direct endpoints.")

        if not model_names:
            candidate_endpoints = [
                f"{self.open_ai_host_address}/models",
                f"{self.base_address}/models",
                f"{self.base_address}/v1/models",
                f"{self.base_address}/list_models",
                f"{self.lollms_host_address}/models",
                f"{self.base_address}/api/models",
            ]
            for endpoint in candidate_endpoints:
                try:
                    resp = requests.get(
                        endpoint,
                        headers=self._lollms_headers(),
                        timeout=10,
                        verify=self.verify
                    )
                    if resp.status_code == 200:
                        parsed = self._extract_models_from_payload(resp.json())
                        if parsed:
                            model_names = parsed
                            break
                except Exception:
                    continue

        models_info = []
        for model_id in model_names:
            if model_id.startswith(generation_prefixes):
                context_length = known_context_lengths.get(model_id, "unknown")
                max_generation = (
                    context_length - prompt_buffer if isinstance(context_length, int) else "unknown"
                )
                models_info.append({
                    "model_name": model_id,
                    "owned_by": "lollms",
                    "created": "N/A",
                    "context_length": context_length,
                    "max_generation": max_generation,
                })
            else:
                models_info.append({
                    "model_name": model_id,
                    "owned_by": "lollms",
                    "created": "N/A",
                    "context_length": None,
                    "max_generation": None,
                })

        return models_info

    def load_model(self, model_name: str) -> bool:
        self.model = model_name
        self.model_name = model_name
        return True

    def ps(self):
        models = self.list_models()
        standardized_models = []
        for m in models:
            standardized_models.append({
                "model_name": m.get("model_name"),
                "size": None, "vram_size": None,
                "gpu_usage_percent": None, "cpu_usage_percent": None,
                "expires_at": None, "parameters_size": None,
                "quantization_level": None, "parent_model": None,
                "context_size": m.get("context_length"),
                "owned_by": m.get("owned_by"), "created": m.get("created"),
            })
        return standardized_models