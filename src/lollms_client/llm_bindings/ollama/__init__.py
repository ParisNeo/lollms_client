from __future__ import annotations

import base64
import json
import os
import platform
import re
import subprocess
import threading
import time
import urllib.request
import zipfile
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional, Union

import pipmaster as pm
import requests
import tiktoken
from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_console import vdebug, verror, vinfo, vsuccess, vwarn


pm.ensure_packages(["ollama>=0.6.2", "pillow", "tiktoken"])

import ollama

from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.lollms_types import ELF_COMPLETION_FORMAT, MSG_TYPE
from lollms_client.lollms_utilities import ImageTokenizer

BindingName = "OllamaBinding"

_OLLAMA_CLOUD_BALANCE_URL = "https://ollama.com/api/balance"
_BALANCE_CACHE_TTL_S = 30.0

_THINK_OPEN = "\n<think>\n"

_THINK_CLOSE = "\n</think>\n"

class _ThinkingStreamTracker:
    """
    Single-purpose state machine that guarantees balanced 
    delimiters across an Ollama streaming response.

    Ollama interleaves `message.thinking` and `message.content` chunks without
    any explicit boundary marker. This tracker detects the thinking↔content
    transitions and synthesizes the closing tag exactly once, either at the
    transition point or at end-of-stream (flush).
    """

    __slots__ = ("in_thinking",)

    def __init__(self) -> None:
        self.in_thinking = False

    def open_think(self) -> str:
        """Enters thinking mode. Returns the opening delimiter (idempotent)."""
        if self.in_thinking:
            return ""
        self.in_thinking = True
        return _THINK_OPEN

    def close_think(self) -> str:
        """Exits thinking mode. Returns the closing delimiter (idempotent)."""
        if not self.in_thinking:
            return ""
        self.in_thinking = False
        return _THINK_CLOSE

    def feed_thinking(self, text: str) -> str:
        """Processes a thinking chunk. Returns text to emit (opener + chunk)."""
        emitted = self.open_think()
        if text:
            emitted += text
        return emitted

    def flush(self) -> str:
        """Closes any dangling think block at end-of-stream. Idempotent."""
        return self.close_think()


def count_tokens_ollama(
    text_to_tokenize: str,
    model_name: str,
    ollama_client: ollama.Client,
) -> int:
    """
    Counts the number of tokens in a given text for a specified Ollama model
    by making a minimal request to the /api/generate endpoint and extracting
    the 'prompt_eval_count' from the response.

    This method is generally more accurate for the specific Ollama model instance
    than using an external tokenizer, but it incurs the overhead of an API call
    and model processing for the prompt.

    Args:
        text_to_tokenize: The string to tokenize.
        model_name: The name of the Ollama model (e.g., "llama3:8b", "mistral").
        ollama_client: An initialized ollama.Client used to perform the request.

    Returns:
        The number of tokens as reported by 'prompt_eval_count'.

    Raises:
        ollama.ResponseError: If the API request fails.
        RuntimeError: For other operational errors.
    """
    res = ollama_client.chat(
        model=model_name,
        messages=[{"role": "system", "content": ""}, {"role": "user", "content": text_to_tokenize}],
        stream=False,
        think=False,
        options={"num_predict": 1},
    )

    return res.prompt_eval_count - 5


class OllamaBinding(LollmsLLMBinding):
    """Ollama-specific binding implementation using the ollama-python library."""

    DEFAULT_HOST_ADDRESS = "http://localhost:11434"

    def __init__(
        self,
        **kwargs,
    ):
        """
        Initialize the Ollama binding.

        Args:
            host_address (str): Host address for the Ollama service. Defaults to DEFAULT_HOST_ADDRESS.
            model_name (str): Name of the model to use. Defaults to empty string.
            service_key (str): Authentication key for the service (used in Authorization header). Defaults to None.
            verify_ssl_certificate (bool): Whether to verify SSL certificates. Defaults to True.
            default_completion_format (ELF_COMPLETION_FORMAT): Default completion format.
        """
        host_address = kwargs.get("host_address")
        _host_address = host_address if host_address is not None else self.DEFAULT_HOST_ADDRESS
        super().__init__(BindingName, **kwargs)
        self.debug = kwargs.get("debug", False)
        self.host_address = _host_address
        self.model_name = kwargs.get("model_name")
        self.service_key = kwargs.get("service_key")
        self.verify_ssl_certificate = kwargs.get("verify_ssl_certificate", True)
        self.default_completion_format = kwargs.get("default_completion_format", ELF_COMPLETION_FORMAT.Chat)
        self.n_threads = kwargs.get("n_threads", -1)
        self.supported_reasoning_efforts = ["low", "medium", "high"]

        if ollama is None:
            raise ImportError("Ollama library is not installed. Please run 'pip install ollama'.")

        self.ollama_client_headers: dict[str, str] = {}
        if self.service_key:
            self.ollama_client_headers["Authorization"] = f"Bearer {self.service_key}"

        self._active_client: ollama.Client | None = None
        self._client_lock = threading.Lock()
        self._balance_cache: dict = {"ts": 0.0, "data": None}
        # Optional independent credentials for the account billing/balance endpoint.
        # The model-serving API key is not always accepted by the account web API
        # (https://ollama.com); a session cookie or account-scoped token may be needed.
        self.balance_cookie = kwargs.get("balance_cookie") or os.environ.get("OLLAMA_BALANCE_COOKIE")
        self.balance_api_key = kwargs.get("balance_api_key") or os.environ.get("OLLAMA_BALANCE_API_KEY")

    def _resolve_think_setting(
        self,
        think: bool | None = None,
        reasoning_effort: str | None = None
    ) -> bool | str:
        """
        Resolves the Ollama thinking control.

        Rule:
          - If think is not True, automatically deactivates thinking (returns False),
            independently of the effort parameter.
          - If think is True, inspects the effort parameter:
            - If effort is None or in ("none", "off", "disabled", "false", "0", ""),
              thought is completely deactivated (returns False).
            - Otherwise maps effort to Ollama's accepted literals ('low', 'medium', 'high') or True.
        """
        if think is not True:
            return False

        if reasoning_effort is None:
            return False

        if isinstance(reasoning_effort, bool):
            return reasoning_effort

        effort_str = str(reasoning_effort).strip().lower()
        if effort_str in ("none", "off", "disabled", "false", "0", ""):
            return False

        # Map higher/alternate effort aliases to Ollama's accepted literals ('low', 'medium', 'high')
        if effort_str in ("max", "maximum", "extreme"):
            return "high"
        if effort_str in ("min", "minimal"):
            return "low"
        if effort_str in ("med",):
            return "medium"
        if effort_str in ("low", "medium", "high"):
            return effort_str
        return True

    def clean_message_images(self, messages: list[dict]) -> list[dict]:
        """
        Ensures all base64-encoded images in the messages list are clean,
        decoded bytes objects (stripping any 'data:image/...;base64,' prefix).

        Additionally enforces the OpenAI-compatible invariant that image
        content may only appear on user-role messages: any images found on a
        system-role message are moved to the first user message (synthesizing
        one if none exists). OpenAI-compatible servers 400-reject payloads
        with system-role images ('System message cannot contain images.').
        """
        cleaned_messages = []
        rescued_images: list = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            images = msg.get("images") or []
            if str(role).lower() == "system":
                rescued_images.extend(images)
                images = []

            text_parts = []
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif item.get("type") in ("input_image", "image_url"):
                        base64_data = item.get("image_url")
                        if isinstance(base64_data, str):
                            cleaned = re.sub(r"^data:image/[^;]+;base64,", "", base64_data)
                            images.append(cleaned)
                        elif isinstance(base64_data, dict):
                            url_val = base64_data.get("url") or base64_data.get("base64") or ""
                            cleaned = re.sub(r"^data:image/[^;]+;base64,", "", url_val)
                            images.append(cleaned)
                content = "\n".join([p for p in text_parts if p.strip()])

            cleaned_images = []
            for img in images:
                if isinstance(img, str):
                    cleaned = re.sub(r"^data:image/[^;]+;base64,", "", img)
                    try:
                        missing_padding = len(cleaned) % 4
                        if missing_padding:
                            cleaned += "=" * (4 - missing_padding)
                        decoded = base64.b64decode(cleaned)
                        cleaned_images.append(decoded)
                    except (ValueError, TypeError) as e:
                        ASCIIColors.warning(f"Failed to decode base64 image data: {e!s}")
                        cleaned_images.append(img)
                else:
                    cleaned_images.append(img)

            cleaned_msg = {
                "role": role,
                "content": content,
            }
            if cleaned_images:
                cleaned_msg["images"] = cleaned_images

            cleaned_messages.append(cleaned_msg)

        if rescued_images:
            first_user_idx = next(
                (i for i, m in enumerate(cleaned_messages) if str(m.get("role", "")).lower() == "user"),
                None,
            )
            if first_user_idx is None:
                cleaned_messages.append({"role": "user", "content": "", "images": rescued_images})
            else:
                target = cleaned_messages[first_user_idx]
                target["images"] = (target.get("images") or []) + rescued_images

        return cleaned_messages

    @contextmanager
    def _client(self):
        """
        Context manager that yields a shared ollama.Client instance
        to leverage connection pooling and prevent Windows socket exhaustion (WinError 10053).
        """
        if not hasattr(self, "_shared_client") or self._shared_client is None:
            self._shared_client = ollama.Client(
                host=self.host_address,
                headers=self.ollama_client_headers if self.ollama_client_headers else None,
                verify=self.verify_ssl_certificate,
            )
        with self._client_lock:
            self._active_client = self._shared_client
        try:
            yield self._shared_client
        finally:
            with self._client_lock:
                self._active_client = None

    def cancel(self) -> None:
        """
        Signal the binding to stop the current generation as soon as possible.
        """
        super().cancel()

    def _stream_chat(
        self,
        response_stream,
        streaming_callback: Callable[[str, MSG_TYPE], None] | None,
        ollama_think: bool | str,
    ) -> str:
        """
        Consumes an Ollama chat stream and returns the assembled response text.

        A single chunk may carry BOTH ``thinking`` and ``content`` simultaneously;
        the thought is emitted first (guaranteeing a balanced ```` block),
        then the content, within the same chunk. When ``think`` is disabled, raw
        thought chunks are suppressed and any inline ``<think>...`` markup
        inside content is stripped.
        """
        tracker = _ThinkingStreamTracker()
        full_response_text = ""
        in_raw_think_content = False
        suppressed_reasoning_parts: list[str] = []

        for chunk in response_stream:
            if self.is_cancelled():
                break

            if hasattr(chunk, "message"):
                msg_obj = chunk.message
                chunk_thinking = getattr(msg_obj, "thinking", None)
                chunk_content = getattr(msg_obj, "content", None)
            elif isinstance(chunk, dict):
                msg_dict = chunk.get("message", {})
                chunk_thinking = msg_dict.get("thinking")
                chunk_content = msg_dict.get("content")
            else:
                chunk_thinking = None
                chunk_content = None

            if not ollama_think:
                if chunk_thinking:
                    suppressed_reasoning_parts.append(chunk_thinking)

                if chunk_content:
                    if "" in chunk_content:
                        in_raw_think_content = True
                        before_think, _, after_think = chunk_content.partition("")
                        if before_think:
                            full_response_text += before_think
                            if streaming_callback:
                                streaming_callback(before_think, MSG_TYPE.MSG_TYPE_CHUNK)
                        chunk_content = after_think

                    if in_raw_think_content:
                        if "</think>" in chunk_content:
                            in_raw_think_content = False
                            _, _, after_think = chunk_content.partition("</think>")
                            chunk_content = after_think
                        else:
                            chunk_content = None

                    if chunk_content:
                        full_response_text += chunk_content
                        if streaming_callback and not streaming_callback(chunk_content, MSG_TYPE.MSG_TYPE_CHUNK):
                            break
                continue

            # Thinking enabled: a chunk may carry thought and content together.
            if chunk_thinking:
                emitted = tracker.feed_thinking(chunk_thinking)
                full_response_text += emitted
                if streaming_callback:
                    streaming_callback(emitted, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)

            if chunk_content:
                closing = tracker.close_think()
                if closing:
                    full_response_text += closing
                    if streaming_callback:
                        streaming_callback(closing, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                full_response_text += chunk_content
                if streaming_callback and not streaming_callback(chunk_content, MSG_TYPE.MSG_TYPE_CHUNK):
                    break

        if ollama_think:
            closing = tracker.flush()
            full_response_text += closing
            if closing and streaming_callback:
                streaming_callback(closing, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
        elif not full_response_text.strip() and suppressed_reasoning_parts:
            reasoning_text = "".join(suppressed_reasoning_parts)
            if reasoning_text.strip():
                ASCIIColors.warning(
                    "[OllamaBinding] Reasoning-only response with think=False; "
                    "surfacing reasoning to avoid an empty turn. "
                    "Enable think=True for proper thought streaming."
                )
                if streaming_callback:
                    try:
                        streaming_callback(reasoning_text, MSG_TYPE.MSG_TYPE_CHUNK)
                    except (RuntimeError, ValueError, TypeError) as exc:
                        ASCIIColors.debug(
                            f"[OllamaBinding] streaming_callback raised on reasoning fallback: {exc!s}"
                        )
                full_response_text = reasoning_text

        return full_response_text


    def unload_model(self, model_name: str | None = None) -> bool:
        """
        Unloads the current model from Ollama's memory/VRAM.
        """
        target_model = model_name or self.model_name
        if not target_model:
            ASCIIColors.warning(f"[{self.binding_name}] No active model to unload.")
            return False
        try:
            with self._client() as client:
                client.generate(model=target_model, keep_alive=0)
            ASCIIColors.success(f"[{self.binding_name}] Successfully requested Ollama to unload model '{target_model}'.")
            return True
        except (ollama.ResponseError, ollama.RequestError, RuntimeError) as e:
            ASCIIColors.warning(f"[{self.binding_name}] Failed to unload Ollama model '{target_model}': {e!s}")
            return False

    def _postprocess_dsml(self, text: str) -> str:
        """Extract DSML tool-call blocks from a full response and convert them to lollms XML."""
        if not getattr(self, "handle_dsml", False) or not text:
            return text
        try:
            tool_calls, cleaned = _extract_dsml_from_text(text)
            if tool_calls:
                xml = _format_tool_calls_to_lollms_xml(tool_calls)
                return (cleaned or "").rstrip() + ("\n" + xml if xml else "")
        except (ValueError, TypeError, AttributeError) as e:
            trace_exception(e)
        return text

    def generate_text(
        self,
        prompt: str,
        images: list[str] | None = None,
        system_prompt: str = "",
        n_predict: int | None = None,
        stream: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
        repeat_last_n: int | None = None,
        seed: int | None = None,
        streaming_callback: Callable[[str, MSG_TYPE], None] | None = None,
        split: bool | None = False,
        user_keyword: str | None = "!@>user:",
        ai_keyword: str | None = "!@>assistant:",
        think: bool | None = False,
        reasoning_effort: str | None = None,
        reasoning_summary: str | None = None,
        **kwargs,
    ) -> str | dict:
        """
        Generate text using the active LLM binding, using instance defaults if parameters are not provided.

        Args:
            prompt (str): The input prompt for text generation.
            images (Optional[list[str]]): List of image file paths for multimodal generation.
            n_predict (Optional[int]): Maximum number of tokens to generate. Uses instance default if None.
            stream (Optional[bool]): Whether to stream the output. Uses instance default if None.
            temperature (Optional[float]): Sampling temperature. Uses instance default if None.
            top_k (Optional[int]): Top-k sampling parameter. Uses instance default if None.
            top_p (Optional[float]): Top-p sampling parameter. Uses instance default if None.
            repeat_penalty (Optional[float]): Penalty for repeated tokens. Uses instance default if None.
            repeat_last_n (Optional[int]): Number of previous tokens to consider for repeat penalty. Uses instance default if None.
            seed (Optional[int]): Random seed for generation. Uses instance default if None.
            streaming_callback (Optional[Callable[[str, str], None]]): Callback function for streaming output.
                - First parameter (str): The chunk of text received.
                - Second parameter (str): The message type (e.g., MSG_TYPE.MSG_TYPE_CHUNK).
            split (Optional[bool]): Put to true if the prompt is a discussion.
            user_keyword (Optional[str]): When splitting we use this to extract user prompt.
            ai_keyword (Optional[str]): When splitting we use this to extract ai prompt.

        Returns:
            Union[str, dict]: Generated text or error dictionary if failed.
        """
        if streaming_callback:
            stream = True

        options = {
            "num_predict": n_predict,
            "temperature": float(temperature) if temperature is not None else None,
            "top_k": top_k,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "repeat_last_n": repeat_last_n,
            "seed": seed,
            "num_ctx": self.forced_ctx_size if self.forced_ctx_size else self.default_ctx_size,
        }
        if self.n_threads > 0:
            options["num_thread"] = self.n_threads

        options = {k: v for k, v in options.items() if v is not None}

        full_response_text = ""
        ollama_think = self._resolve_think_setting(think, reasoning_effort)
        if not ollama_think:
            options["think"] = False

        ASCIIColors.info(
            f"[OllamaBinding.generate_text] think={think}, reasoning_effort={reasoning_effort} "
            f"-> resolved think={ollama_think}"
        )

        try:
            with self._client() as client:
                if images:
                    processed_images = []
                    for img_path in images:
                        if isinstance(img_path, str):
                            cleaned = re.sub(r"^data:image/[^;]+;base64,", "", img_path)
                            try:
                                missing_padding = len(cleaned) % 4
                                if missing_padding:
                                    cleaned += "=" * (4 - missing_padding)
                                decoded = base64.b64decode(cleaned)
                                processed_images.append(decoded)
                            except (ValueError, TypeError) as e:
                                ASCIIColors.warning(f"Failed to decode base64 image data: {e!s}")
                                processed_images.append(img_path)
                        else:
                            processed_images.append(img_path)

                    messages = [
                        {"role": "system", "content": system_prompt},
                    ]
                    if split:
                        messages += self.split_discussion(prompt, user_keyword=user_keyword, ai_keyword=ai_keyword)
                        if processed_images:
                            messages[-1]["images"] = processed_images
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": prompt,
                                "images": processed_images if processed_images else None,
                            }
                        )
                else:
                    messages = [
                        {"role": "system", "content": system_prompt},
                    ]
                    if split:
                        messages += self.split_discussion(prompt, user_keyword=user_keyword, ai_keyword=ai_keyword)
                    else:
                        messages.append({"role": "user", "content": prompt})

                alternated_messages = self.clean_and_alternate_messages(messages)
                chat_kwargs = {
                    "model": self.model_name,
                    "messages": alternated_messages,
                    "stream": bool(stream),
                    "think": ollama_think,
                    "options": options if options else None,
                }

                if self.debug:
                    ASCIIColors.cyan(f"[{self.binding_name}] Sending chat request to Ollama:")
                    ASCIIColors.cyan(f"  • Model: {self.model_name} | Think: {ollama_think}")

                if stream:
                    response_stream = client.chat(**chat_kwargs)
                    return self._stream_chat(response_stream, streaming_callback, ollama_think)

                else:
                    response = client.chat(**chat_kwargs)
                    full_response_text = response.message.content or ""
                    if not ollama_think:
                        full_response_text = re.sub(r' thinking.*?</think>', '', full_response_text, flags=re.DOTALL).strip()
                        if not full_response_text.strip():
                            raw_reasoning = getattr(response.message, "thinking", None)
                            if raw_reasoning and str(raw_reasoning).strip():
                                ASCIIColors.warning(
                                    "[OllamaBinding] Reasoning-only response with think=False; "
                                    "surfacing reasoning to avoid an empty turn."
                                )
                                full_response_text = str(raw_reasoning)
                    elif response.message.thinking:
                        full_response_text = f"\n thinking\n{response.message.thinking}\n</think>\n" + full_response_text
                    return full_response_text

        except ollama.ResponseError as e:
            error_message = f"Ollama API ResponseError: {e.error or 'Unknown error'} (status code: {e.status_code})"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except ollama.RequestError as e:
            error_message = f"Ollama API RequestError: {e!s}"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except Exception as ex:
            error_message = f"An unexpected error occurred: {ex!s}"
            trace_exception(ex)
            raise RuntimeError(error_message) from ex

    def generate_from_messages(
        self,
        messages: list[dict],
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        repeat_last_n: Optional[int] = None,
        seed: Optional[int] = None,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None,
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        **kwargs,
    ) -> Union[str, dict]:
        options = {}
        if n_predict is not None:
            options["num_predict"] = n_predict
        if temperature is not None:
            options["temperature"] = float(temperature)
        if top_k is not None:
            options["top_k"] = top_k
        if top_p is not None:
            options["top_p"] = top_p
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty
        if repeat_last_n is not None:
            options["repeat_last_n"] = repeat_last_n
        if seed is not None:
            options["seed"] = seed
        if self.n_threads > 0:
            options["num_thread"] = self.n_threads
        if self.forced_ctx_size is not None:
            options["num_ctx"] = self.forced_ctx_size
        elif self.default_ctx_size:
            options["num_ctx"] = self.default_ctx_size

        alternated_messages = self.clean_and_alternate_messages(messages)
        ollama_messages = self.clean_message_images(alternated_messages)
        full_response_text = ""
        ollama_think = self._resolve_think_setting(think, reasoning_effort)
        if not ollama_think:
            options["think"] = False

        ASCIIColors.info(
            f"[OllamaBinding.generate_from_messages] think={think}, reasoning_effort={reasoning_effort} "
            f"-> resolved think={ollama_think}"
        )

        try:
            with self._client() as client:
                chat_kwargs = {
                    "model": self.model_name,
                    "messages": ollama_messages,
                    "stream": bool(stream),
                    "think": ollama_think,
                    "options": options if options else None,
                }

                if self.debug:
                    ASCIIColors.cyan(f"[{self.binding_name}] Sending chat request to Ollama: Model={self.model_name}, Think={ollama_think}")

                if stream:
                    response_stream = client.chat(**chat_kwargs)
                    tracker = _ThinkingStreamTracker()
                    in_raw_think_content = False
                    suppressed_reasoning_parts = []

                    for chunk in response_stream:
                        if self.is_cancelled():
                            break

                        if hasattr(chunk, "message"):
                            msg_obj = chunk.message
                            chunk_thinking = getattr(msg_obj, "thinking", None)
                            chunk_content = getattr(msg_obj, "content", None)
                        elif isinstance(chunk, dict):
                            msg_dict = chunk.get("message", {})
                            chunk_thinking = msg_dict.get("thinking")
                            chunk_content = msg_dict.get("content")
                        else:
                            chunk_thinking = None
                            chunk_content = None

                        # If thinking is deactivated, suppress thoughts completely
                        if not ollama_think:
                            if chunk_thinking:
                                suppressed_reasoning_parts.append(chunk_thinking)
                                if not chunk_content:
                                    continue

                            if chunk_content:
                                if " thinking" in chunk_content:
                                    in_raw_think_content = True
                                    before_think, _, after_think = chunk_content.partition(" thinking")
                                    if before_think:
                                        full_response_text += before_think
                                        if streaming_callback:
                                            streaming_callback(before_think, MSG_TYPE.MSG_TYPE_CHUNK)
                                    chunk_content = after_think

                                if in_raw_think_content:
                                    if "</think>" in chunk_content:
                                        in_raw_think_content = False
                                        _, _, after_think = chunk_content.partition(" response")
                                        chunk_content = after_think
                                    else:
                                        continue

                                if chunk_content:
                                    full_response_text += chunk_content
                                    if streaming_callback:
                                        if not streaming_callback(chunk_content, MSG_TYPE.MSG_TYPE_CHUNK):
                                            break
                            continue

                        # Thinking is enabled
                        if chunk_thinking:
                            emitted = tracker.feed_thinking(chunk_thinking)
                            full_response_text += emitted
                            if streaming_callback:
                                streaming_callback(emitted, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                            # A chunk may carry the closing thought piece AND the first
                            # content token; never drop the content that rides along.
                            if not chunk_content:
                                continue

                        if chunk_content:
                            closing = tracker.close_think()
                            if closing:
                                full_response_text += closing
                                if streaming_callback:
                                    streaming_callback(closing, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                            full_response_text += chunk_content
                            if streaming_callback:
                                if not streaming_callback(chunk_content, MSG_TYPE.MSG_TYPE_CHUNK):
                                    break

                    if ollama_think:
                        closing = tracker.flush()
                        full_response_text += closing
                        if closing and streaming_callback:
                            streaming_callback(closing, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)
                    elif not full_response_text.strip() and suppressed_reasoning_parts:
                        reasoning_text = "".join(suppressed_reasoning_parts)
                        if reasoning_text.strip():
                            ASCIIColors.warning(
                                "[OllamaBinding] Reasoning-only response with think=False; "
                                "surfacing reasoning to avoid an empty turn. "
                                "Enable think=True for proper thought streaming."
                            )
                            if streaming_callback:
                                try:
                                    streaming_callback(reasoning_text, MSG_TYPE.MSG_TYPE_CHUNK)
                                except Exception:
                                    pass
                            full_response_text = reasoning_text
                    return full_response_text
                else:
                    response = client.chat(**chat_kwargs)
                    full_response_text = response.message.content or ""
                    if not ollama_think:
                        full_response_text = re.sub(r' thinking.*?</think>', '', full_response_text, flags=re.DOTALL).strip()
                    elif response.message.thinking:
                        full_response_text = f"\n thinking\n{response.message.thinking}\n</think>\n" + full_response_text
                    return full_response_text

        except ollama.ResponseError as e:
            error_message = f"Ollama API ResponseError: {e.error or 'Unknown error'} (status code: {e.status_code})"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except ollama.RequestError as e:
            error_message = f"Ollama API RequestError: {e!s}"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except Exception as ex:
            error_message = f"An unexpected error occurred: {ex!s}"
            trace_exception(ex)
            raise RuntimeError(error_message) from ex

    def tokenize(self, text: str) -> list:
        """
        Tokenize the input text into a list of characters.

        Args:
            text (str): The text to tokenize.

        Returns:
            list: List of individual characters.
        """
        if text is None:
            return []
        return tiktoken.model.encoding_for_model("gpt-3.5-turbo").encode(text, disallowed_special=())

    def detokenize(self, tokens: list) -> str:
        """
        Convert a list of tokens back to text.

        Args:
            tokens (list): List of tokens (characters) to detokenize.

        Returns:
            str: Detokenized text.
        """
        return tiktoken.model.encoding_for_model("gpt-3.5-turbo").decode(tokens)

    def count_tokens(self, text: str) -> int:
        """
        Count tokens from a text using the Ollama server's /api/tokenize endpoint.

        Args:
            text (str): Text to count tokens from.

        Returns:
            int: Number of tokens in text. Returns -1 on error.
        """
        if not self.model_name:
            ASCIIColors.warning("Cannot count tokens, model_name is not set.")
            return -1
        return len(self.tokenize(text))

    def count_image_tokens(self, image: str) -> int:
        """
        Estimate the number of tokens for an image using ImageTokenizer based on self.model_name.

        Args:
            image (str): Image to count tokens from. Either base64 string, path to image file, or URL.

        Returns:
            int: Estimated number of tokens for the image. Returns -1 on error.
        """
        try:
            return ImageTokenizer(self.model_name).count_image_tokens(image)
        except Exception as e:
            ASCIIColors.warning(f"Could not estimate image tokens: {e!s}")
            return -1

    def embed(self, text: str, **kwargs) -> list[float]:
        """
        Get embeddings for the input text using Ollama API.

        Args:
            text (str): Input text to embed.
            **kwargs: Optional arguments. Can include 'model' to override self.model_name,
                      and 'options' dictionary for Ollama embedding options.

        Returns:
            list[float]: The embedding vector.

        Raises:
            RuntimeError: if embedding fails or Ollama client is not available.
        """
        model_to_use = kwargs.get("model", "bge-m3")
        if not model_to_use:
            raise ValueError("Model name for embedding must be specified either in init or via kwargs.")

        ollama_options = kwargs.get("options", None)
        try:
            with self._client() as client:
                response = client.embeddings(
                    model=model_to_use,
                    prompt=text,
                    options=ollama_options,
                )
                return response["embedding"]
        except ollama.ResponseError as e:
            error_message = f"Ollama API Embeddings ResponseError: {e.error or 'Unknown error'} (status code: {e.status_code})"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except ollama.RequestError as e:
            error_message = f"Ollama API Embeddings RequestError: {e!s}"
            ASCIIColors.error(error_message)
            raise RuntimeError(error_message) from e
        except Exception as ex:
            trace_exception(ex)
            raise RuntimeError(f"Embedding failed: {ex!s}") from ex

    # Hosts that identify the Ollama Cloud subscription service. `api.ollama.com`
    # is the model-serving endpoint while `ollama.com` is the account/billing host.
    _CLOUD_HOST_MARKERS = ("ollama.com", "api.ollama.com")

    @property
    def is_default_local_host(self) -> bool:
        """True when host_address is the stock local Ollama endpoint."""
        return (self.host_address or "").rstrip("/").lower() == self.DEFAULT_HOST_ADDRESS.rstrip("/").lower()

    @property
    def is_cloud_subscription(self) -> bool:
        """
        True when the binding targets the Ollama Cloud subscription service.

        Cloud is assumed when:

            * ``host_address`` is an explicit ``*.ollama.com`` host, OR
            * an explicit balance credential (``balance_cookie`` / ``balance_api_key``)
            is configured, OR
            * a ``service_key`` is configured while ``host_address`` is the stock
            local endpoint (the user supplied a cloud key without overriding host).

        This is intentionally based on binding configuration only — no ambient
        environment variables — so the balance query always reflects how *this*
        binding is set up.
        """
        host = (self.host_address or "").lower()
        if any(marker in host for marker in self._CLOUD_HOST_MARKERS):
            return True
        if getattr(self, "balance_cookie", None) or getattr(self, "balance_api_key", None):
            return True
        if self.service_key and self.is_default_local_host:
            return True
        return False

    @property
    def supports_vision(self) -> bool:
        """
        Dynamically determine if the active model supports vision.
        """
        if not self.model_name:
            return False
        try:
            with self._client() as client:
                info = client.show(self.model_name)

                details = info.get("details", {})
                families = details.get("families", []) or [details.get("family", "")]
                families = [f.lower() for f in families if f]

                if any(f in families for f in ("llava", "mllama", "clip", "vision")):
                    return True

                model_info = info.get("model_info", {})
                for key in model_info:
                    key_lower = key.lower()
                    if "vision" in key_lower or "clip" in key_lower or "projector" in key_lower:
                        return True

            return False
        except Exception as e:
            vwarn(f"Failed to determine vision support for '{self.model_name}': {e!s}")
            return True

    @staticmethod
    def _coerce_balance_value(raw: Any) -> Optional[float]:
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, dict):
            for key in ("available", "balance", "amount", "total", "remaining"):
                value = raw.get(key)
                if value is not None:
                    return OllamaBinding._coerce_balance_value(value)
            return None
        text = str(raw).strip().replace("$", "").replace(",", "")
        try:
            return float(text)
        except ValueError:
            return None

    def _extract_cloud_balance(self, data: Dict[str, Any]) -> Dict[str, Any]:
            """
            Normalizes the documented /api/balance payload.

            Standard shape::

                {
                  "included":  {"balance_usd": 12.34, "allowance_usd": 20.0,
                                "period": {"from": "...", "until": "..."}},
                  "purchased": {"balance_usd": 25}
                }

            Legacy plans substitute ``included`` with ``session``/``weekly`` blocks
            carrying ``remaining_percent`` (0-100) and ``resets_at``.
            """
            extracted: Dict[str, Any] = {}

            def _first_present(mapping: Dict[str, Any], *keys: str) -> Any:
                """Returns the first value whose key exists (0.0 is a valid value)."""
                for key in keys:
                    if key in mapping and mapping[key] is not None:
                        return mapping[key]
                return None

            included = data.get("included")
            if isinstance(included, dict):
                included_balance = self._coerce_balance_value(included.get("balance_usd"))
                if included_balance is not None:
                    extracted["included"] = included_balance
                allowance = self._coerce_balance_value(included.get("allowance_usd"))
                if allowance is not None:
                    extracted["included_allowance"] = allowance
                period = included.get("period")
                if isinstance(period, dict):
                    extracted["period"] = period
                for bucket in ("session", "weekly"):
                    block = included.get(bucket)
                    if isinstance(block, dict):
                        remaining_percent = block.get("remaining_percent")
                        if remaining_percent is not None:
                            extracted[f"included_{bucket}_remaining_percent"] = remaining_percent
                        resets_at = block.get("resets_at")
                        if resets_at is not None:
                            extracted[f"included_{bucket}_resets_at"] = resets_at

            purchased = data.get("purchased")
            if isinstance(purchased, dict):
                purchased_balance = self._coerce_balance_value(purchased.get("balance_usd"))
                if purchased_balance is not None:
                    extracted["purchased"] = purchased_balance

            # Legacy flat shapes kept for robustness against older/team payloads.
            # NOTE: no `or`-chain on numeric values — a genuine 0.0 balance is valid
            # and must not fall through to a sibling field.
            if "included" not in extracted:
                legacy_included = self._coerce_balance_value(
                    _first_present(data, "availableBalance", "available_balance")
                )
                if legacy_included is not None:
                    extracted["included"] = legacy_included
            if "balance" not in extracted:
                flat_balance = self._coerce_balance_value(
                    _first_present(data, "balance", "credits", "credit")
                )
                if flat_balance is not None:
                    extracted["balance"] = flat_balance

            if "balance" not in extracted and ("included" in extracted or "purchased" in extracted):
                extracted["balance"] = (extracted.get("included") or 0.0) + (extracted.get("purchased") or 0.0)

            return extracted

    @staticmethod
    def _sanitize_token(raw: Optional[str]) -> Optional[str]:
        """Strips whitespace, surrounding quotes and a leading 'Bearer ' prefix."""
        if not raw:
            return None
        cleaned = str(raw).strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()
        if cleaned.lower().startswith("bearer "):
            cleaned = cleaned[7:].strip()
        return cleaned or None

    def _balance_candidate_tokens(self) -> list[tuple[str, str]]:
            """
            Ordered ``(token, source)`` candidates for the balance request.

            Only credentials **configured on this binding** are used (never ambient
            environment variables, which caused stale keys to shadow the working
            one). Precedence:

              1. ``balance_api_key`` — explicit override, if the caller supplied one.
              2. ``service_key`` — the very same key already used for inference.

            Tokens are sanitized and deduplicated by value.
            """
            raw_sources = (
                (self.balance_api_key, "balance_api_key"),
                (self.service_key, "service_key"),
            )
            seen: set[str] = set()
            candidates: list[tuple[str, str]] = []
            for raw, source in raw_sources:
                token = self._sanitize_token(raw)
                if token and token not in seen:
                    seen.add(token)
                    candidates.append((token, source))
            return candidates

    @staticmethod
    def _balance_headers_for(token: str) -> Dict[str, str]:
        """Builds the auth headers for a specific balance token."""
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        }

    def _balance_headers(self) -> Dict[str, str]:
        """Backward-compatible wrapper returning the primary token's headers."""
        candidates = self._balance_candidate_tokens()
        if not candidates:
            return {"Accept": "application/json"}
        return self._balance_headers_for(candidates[0][0])

    def _balance_urls(self) -> list[str]:
            """
            Returns the only documented balance endpoint.

            The Ollama Cloud API reference explicitly documents
            ``GET https://ollama.com/api/balance`` using the same
            ``Authorization: Bearer <token>`` key as inference. Probing alternate
            hosts wastes the shared 10 requests/minute rate-limit budget, so we
            target the canonical URL exclusively.
            """
            return [_OLLAMA_CLOUD_BALANCE_URL]

    def get_user_balance(self) -> Dict[str, Any]:
            """
            Queries the account balance from ``GET https://ollama.com/api/balance``.

            Auth is a plain ``Authorization: Bearer <token>`` header where ``<token>``
            is an Ollama Cloud account API key. Only credentials **configured on this
            binding** are used (no ambient environment variables):

              1. ``balance_api_key`` — explicit override, if supplied.
              2. ``service_key`` — the same key already used for inference.

            The first token that returns 200 wins; the winning source is reported via
            ``auth_source`` so future debugging is trivial. Never raises; always
            returns a dict. Rate budget (10 req/min shared across keys/devices) is
            respected via a 30s cache and a single-endpoint query.
            """
            if not self.is_cloud_subscription:
                message = (
                    "Balance is only available for Ollama Cloud subscriptions. "
                    "Configure an Ollama Cloud service_key on this binding or point "
                    "host_address at 'https://ollama.com'. Local Ollama servers have "
                    "no balance endpoint."
                )
                ASCIIColors.error(f"[OllamaBinding.get_user_balance] {message}")
                return {"status": False, "message": message}

            now = time.time()
            cached = self._balance_cache.get("data")
            if cached is not None and now - self._balance_cache.get("ts", 0.0) < _BALANCE_CACHE_TTL_S:
                return cached

            candidates = self._balance_candidate_tokens()
            if not candidates:
                message = (
                    "No credential configured on this binding. Set service_key (or "
                    "balance_api_key) to your Ollama Cloud account API key."
                )
                ASCIIColors.error(f"[OllamaBinding.get_user_balance] {message}")
                return {"status": False, "message": message}

            url = _OLLAMA_CLOUD_BALANCE_URL
            attempted_sources: list[str] = []
            last_error: Dict[str, Any] = {}

            for token, source in candidates:
                attempted_sources.append(source)
                masked = (
                    f"{token[:6]}…{token[-4:]}(len={len(token)})"
                    if len(token) > 12
                    else f"(len={len(token)})"
                )
                ASCIIColors.info(
                    f"[OllamaBinding.get_user_balance] Source '{source}' -> {url} {masked}"
                )
                try:
                    response = requests.get(
                        url,
                        headers=self._balance_headers_for(token),
                        verify=self.verify_ssl_certificate,
                        timeout=15,
                    )
                except requests.exceptions.RequestException as e:
                    last_error = {
                        "status": False,
                        "message": f"Failed to reach {url} using '{source}': {e}",
                    }
                    ASCIIColors.error(f"[OllamaBinding.get_user_balance] {last_error['message']}")
                    continue

                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        retry_seconds = int(retry_after) if retry_after is not None else None
                    except ValueError:
                        retry_seconds = None
                    message = (
                        "Rate limited by the Ollama Cloud balance endpoint "
                        "(10 requests/minute shared across API keys and devices)."
                    )
                    ASCIIColors.warning(
                        f"[OllamaBinding.get_user_balance] {message} retry_after={retry_seconds}"
                    )
                    return {
                        "status": False,
                        "message": message,
                        "retry_after": retry_seconds,
                        "status_code": 429,
                    }

                if response.status_code in (401, 403):
                    last_error = {
                        "status": False,
                        "message": (
                            f"{url} rejected '{source}' (HTTP {response.status_code}, "
                            f"body={response.text.strip()[:200]!r}). The configured "
                            "service_key is not accepted by the account balance endpoint. "
                            "Verify it is the account API key from "
                            "https://ollama.com/settings/keys (team/org inference keys "
                            "may be rejected here), or set balance_api_key explicitly "
                            "on this binding."
                        ),
                        "status_code": response.status_code,
                    }
                    ASCIIColors.error(f"[OllamaBinding.get_user_balance] {last_error['message']}")
                    continue

                if response.status_code != 200:
                    last_error = {
                        "status": False,
                        "message": (
                            f"{url} returned HTTP {response.status_code} "
                            f"for source '{source}'."
                        ),
                        "status_code": response.status_code,
                    }
                    ASCIIColors.error(
                        f"[OllamaBinding.get_user_balance] {last_error['message']} "
                        f"body={response.text.strip()[:300]!r}"
                    )
                    continue

                try:
                    data = response.json()
                except ValueError:
                    last_error = {
                        "status": False,
                        "message": f"{url} returned non-JSON for source '{source}'.",
                        "status_code": 200,
                    }
                    ASCIIColors.error(
                        f"[OllamaBinding.get_user_balance] {last_error['message']} "
                        f"body={response.text.strip()[:300]!r}"
                    )
                    continue

                ASCIIColors.debug(
                    f"[OllamaBinding.get_user_balance] Raw payload: "
                    f"{json.dumps(data, default=str)[:1000]}"
                )
                result: Dict[str, Any] = {
                    "status": True,
                    "data": data,
                    "endpoint": url,
                    "auth_source": source,
                }
                extracted = self._extract_cloud_balance(data) if isinstance(data, dict) else {}

                if "balance" in extracted:
                    result["balance"] = extracted["balance"]
                    detail_parts: list[str] = []
                    included_val = extracted.get("included")
                    purchased_val = extracted.get("purchased")
                    if included_val is not None:
                        detail_parts.append(f"included=${included_val:.2f}")
                    if purchased_val is not None:
                        detail_parts.append(f"purchased=${purchased_val:.2f}")
                    detail = f" ({', '.join(detail_parts)})" if detail_parts else ""
                    ASCIIColors.success(
                        f"[OllamaBinding.get_user_balance] Balance: "
                        f"${extracted['balance']:.2f}{detail}"
                    )

                for key in (
                    "included",
                    "included_allowance",
                    "purchased",
                    "included_session_remaining_percent",
                    "included_weekly_remaining_percent",
                    "included_session_resets_at",
                    "included_weekly_resets_at",
                    "period",
                    "grants_count",
                ):
                    if key in extracted:
                        result[key] = extracted[key]

                has_legacy_plan = any(k.endswith("_remaining_percent") for k in extracted)
                if "balance" not in extracted and not has_legacy_plan:
                    message = (
                        "Balance endpoint succeeded but no recognizable balance field "
                        "(included.balance_usd / purchased.balance_usd / legacy "
                        "included.session.remaining_percent) was found in the payload."
                    )
                    ASCIIColors.warning(
                        f"[OllamaBinding.get_user_balance] {message} "
                        f"Payload keys: "
                        f"{list(data.keys()) if isinstance(data, dict) else type(data)}"
                    )
                    result["message"] = message
                elif has_legacy_plan and "balance" not in extracted:
                    result["balance"] = None
                    result["legacy_plan"] = True

                self._balance_cache = {"ts": now, "data": result}
                return result

            failure: Dict[str, Any] = dict(last_error) if last_error else {
                "status": False,
                "message": "Unable to obtain balance from any configured credential.",
            }
            failure["attempted_sources"] = attempted_sources
            failure["message"] = (
                f"{failure.get('message', '')} Tried binding credentials: "
                f"{', '.join(attempted_sources)}. Ensure service_key is the Ollama "
                "Cloud account API key from https://ollama.com/settings/keys, or set "
                "balance_api_key explicitly on this binding."
            )
            return failure

    def get_model_info(self) -> dict:
        """
        Return information about the current Ollama model setup.

        Returns:
            dict: Dictionary containing binding name, version, host address, and model name.
        """
        return {
            "name": self.binding_name,
            "version": pm.get_installed_version("ollama") if ollama else "unknown",
            "host_address": self.host_address,
            "model_name": self.model_name,
            "supports_structured_output": False,
            "supports_vision": self.supports_vision,
        }

    def pull_model(self, model_name: str, progress_callback: Callable[[dict], None] | None = None, **kwargs) -> dict:
        """
        Pulls a model from the Ollama library.

        Args:
            model_name (str): The name of the model to pull.
            progress_callback (Callable[[dict], None] | None): A callback function that receives progress updates.
                The dict typically contains 'status', 'completed', 'total'.

        Returns:
            dict: Dictionary with status (bool) and message (str).
        """
        try:
            with self._client() as client:
                ASCIIColors.info(f"Pulling model {model_name}...")
                for progress in client.pull(model_name, stream=True):
                    if progress_callback:
                        progress_callback(progress)

                    status = progress.get("status", "")
                    completed = progress.get("completed")
                    total = progress.get("total")

                    if completed and total:
                        percent = (completed / total) * 100
                        print(f"\r{status}: {percent:.2f}%", end="", flush=True)
                    else:
                        print(f"\r{status}", end="", flush=True)

                print()
                msg = f"Model {model_name} pulled successfully."
                ASCIIColors.success(msg)
                return {"status": True, "message": msg}

        except ollama.ResponseError as e:
            msg = f"Ollama API Pull Error: {e.error or 'Unknown error'} (status code: {e.status_code})"
            ASCIIColors.error(msg)
            return {"status": False, "message": msg}
        except ollama.RequestError as e:
            msg = f"Ollama API Request Error: {e!s}"
            ASCIIColors.error(msg)
            return {"status": False, "message": msg}
        except Exception as ex:
            msg = f"An unexpected error occurred while pulling model: {ex!s}"
            ASCIIColors.error(msg)
            trace_exception(ex)
            return {"status": False, "message": msg}

    def get_zoo(self) -> list[dict[str, Any]]:
        """
        Returns a list of models available for download.
        each entry is a dict with:
        name, description, size, type, link
        """
        return [
            {"name": "Llama3 8B", "description": "Meta's Llama 3 8B model. Good for general purpose chat.", "size": "4.7GB", "type": "model", "link": "llama3"},
            {"name": "Llama3 70B", "description": "Meta's Llama 3 70B model. High capability.", "size": "40GB", "type": "model", "link": "llama3:70b"},
            {"name": "Phi-3 Mini", "description": "Microsoft's Phi-3 Mini 3.8B model. Lightweight and capable.", "size": "2.3GB", "type": "model", "link": "phi3"},
            {"name": "Phi-3 Medium", "description": "Microsoft's Phi-3 Medium 14B model.", "size": "7.9GB", "type": "model", "link": "phi3:medium"},
            {"name": "Mistral 7B", "description": "Mistral AI's 7B model v0.3.", "size": "4.1GB", "type": "model", "link": "mistral"},
            {"name": "Mixtral 8x7B", "description": "Mistral AI's Mixture of Experts model.", "size": "26GB", "type": "model", "link": "mixtral"},
            {"name": "Gemma 2 9B", "description": "Google's Gemma 2 9B model.", "size": "5.4GB", "type": "model", "link": "gemma2"},
            {"name": "Gemma 2 27B", "description": "Google's Gemma 2 27B model.", "size": "16GB", "type": "model", "link": "gemma2:27b"},
            {"name": "Qwen 2.5 7B", "description": "Alibaba Cloud's Qwen2.5 7B model.", "size": "4.5GB", "type": "model", "link": "qwen2.5"},
            {"name": "Qwen 2.5 Coder 7B", "description": "Alibaba Cloud's Qwen2.5 Coder 7B model.", "size": "4.5GB", "type": "model", "link": "qwen2.5-coder"},
            {"name": "CodeLlama 7B", "description": "Meta's CodeLlama 7B model.", "size": "3.8GB", "type": "model", "link": "codellama"},
            {"name": "LLaVA 7B", "description": "Visual instruction tuning model (Vision).", "size": "4.5GB", "type": "model", "link": "llava"},
            {"name": "Nomic Embed Text", "description": "A high-performing open embedding model.", "size": "274MB", "type": "embedding", "link": "nomic-embed-text"},
            {"name": "DeepSeek Coder V2", "description": "DeepSeek Coder V2 model.", "size": "8.9GB", "type": "model", "link": "deepseek-coder-v2"},
            {"name": "OpenHermes 2.5 Mistral", "description": "High quality finetune of Mistral 7B.", "size": "4.1GB", "type": "model", "link": "openhermes"},
            {"name": "Dolphin Phi", "description": "Uncensored Dolphin fine-tune of Phi-2.", "size": "1.6GB", "type": "model", "link": "dolphin-phi"},
            {"name": "TinyLlama", "description": "A compact 1.1B model.", "size": "637MB", "type": "model", "link": "tinyllama"},
        ]

    def download_from_zoo(self, index: int, progress_callback: Callable[[dict], None] | None = None) -> dict:
        """
        Downloads a model from the zoo using its index.
        """
        zoo = self.get_zoo()
        if index < 0 or index >= len(zoo):
            msg = "Index out of bounds"
            ASCIIColors.error(msg)
            return {"status": False, "message": msg}
        item = zoo[index]
        return self.pull_model(item["link"], progress_callback=progress_callback)

    def install_ollama(self, callback: Callable[[dict], None] | None = None, **kwargs) -> dict:
        """
        Installs Ollama based on the operating system.
        """
        system = platform.system()

        def report_progress(status, message, completed=0, total=100):
            if callback:
                callback({"status": status, "message": message, "completed": completed, "total": total})
            else:
                print(f"{status}: {message}")

        try:
            if system == "Linux":
                report_progress("working", "Detected Linux. Running installation script...", 10, 100)
                cmd = "curl -fsSL https://ollama.com/install.sh | sh"
                process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                _, stderr = process.communicate()

                if process.returncode == 0:
                    report_progress("success", "Ollama installed successfully on Linux.", 100, 100)
                    return {"status": True, "message": "Ollama installed successfully."}
                else:
                    msg = f"Installation failed: {stderr!s}"
                    report_progress("error", msg, 0, 0)
                    return {"status": False, "error": msg}

            elif system == "Windows":
                report_progress("working", "Detected Windows. Downloading OllamaSetup.exe...", 10, 100)
                url = "https://ollama.com/download/OllamaSetup.exe"
                filename = "OllamaSetup.exe"

                try:
                    def dl_callback(count, block_size, total_size):
                        percent = int(count * block_size * 100 / total_size)
                        report_progress("working", f"Downloading... {percent}%", percent, 100)

                    urllib.request.urlretrieve(url, filename, dl_callback)
                except Exception as e:
                    return {"status": False, "error": f"Failed to download installer: {e!s}"}

                report_progress("working", "Running installer...", 90, 100)
                try:
                    subprocess.run([filename], check=True)
                    report_progress("success", "Installer launched. Please complete the installation.", 100, 100)
                    return {"status": True, "message": "Installer launched."}
                except Exception as e:
                    return {"status": False, "error": f"Failed to launch installer: {e!s}"}

            elif system == "Darwin":
                report_progress("working", "Detected macOS. Downloading Ollama...", 10, 100)
                url = "https://ollama.com/download/Ollama-darwin.zip"
                filename = "Ollama-darwin.zip"

                try:
                    def dl_callback(count, block_size, total_size):
                        percent = int(count * block_size * 100 / total_size)
                        report_progress("working", f"Downloading... {percent}%", percent, 100)

                    urllib.request.urlretrieve(url, filename, dl_callback)
                except Exception as e:
                    return {"status": False, "error": f"Failed to download: {e!s}"}

                report_progress("working", "Unzipping...", 80, 100)
                with zipfile.ZipFile(filename, "r") as zip_ref:
                    zip_ref.extractall("Ollama_Install")

                report_progress("success", "Ollama downloaded and extracted to 'Ollama_Install'. Please move 'Ollama.app' to Applications.", 100, 100)
                return {"status": True, "message": "Downloaded and extracted. Please install Ollama.app manually."}

            else:
                return {"status": False, "error": f"Unsupported OS: {system}"}

        except Exception as e:
            trace_exception(e)
            return {"status": False, "error": str(e)}

    def list_models(self) -> list[dict[str, str]]:
        """
        Lists available models from the Ollama service using the ollama-python library.
        The returned list of dictionaries matches the format of the original template.

        Returns:
            list[dict[str, str]]: A list of model information dictionaries.
                Each dict has 'model_name', 'owned_by', 'created_datetime'.
        """
        try:
            with self._client() as client:
                ASCIIColors.debug(f"Listing ollama models from {self.host_address}")
                response_data = client.list()

                model_info_list = []
                if "models" in response_data:
                    for model_entry in response_data["models"]:
                        model_info_list.append(
                            {
                                "model_name": model_entry.get("model"),
                                "owned_by": "",
                                "created_datetime": model_entry.get("modified_at"),
                            }
                        )
                return model_info_list
        except ollama.ResponseError as e:
            ASCIIColors.error(f"Ollama API list_models ResponseError: {e.error or 'Unknown error'} (status code: {e.status_code}) from {self.host_address}")
            return []
        except ollama.RequestError as e:
            ASCIIColors.error(f"Ollama API list_models RequestError: {e!s} from {self.host_address}")
            return []
        except Exception as ex:
            trace_exception(ex)
            return []

    def load_model(self, model_name: str) -> bool:
        """
        Set the model name for subsequent operations. Ollama loads models on demand.

        Args:
            model_name (str): Name of the model to set.

        Returns:
            bool: True if model name is set.
        """
        self.model_name = model_name
        ASCIIColors.info(f"Ollama model set to: {model_name}. It will be loaded by the server on first use.")
        return True

    def _get_ctx_size(self, model_name: Optional[str] = None) -> Optional[int]:
        """
        Retrieves the context size for an Ollama model.

        The effective context size is the ``num_ctx`` parameter if overridden in the
        Modelfile, otherwise it falls back to the model's default context length from
        its architecture details. As a final failsafe, the base-class heuristic is used.
        """
        if model_name is None:
            model_name = self.model_name
            if not model_name:
                ASCIIColors.warning("Model name not specified and no default model set.")
                return None

        try:
            import requests

            url = f"{self.host_address}/api/show"
            headers = {}
            if self.service_key:
                headers["Authorization"] = f"Bearer {self.service_key}"

            response = requests.post(
                url,
                json={"name": model_name},
                headers=headers,
                verify=self.verify_ssl_certificate,
                timeout=10,
            )
            response.raise_for_status()
            info = response.json()

            parameters = info.get("parameters", "") or ""
            num_ctx = None
            for param in str(parameters).split("\n"):
                stripped = param.strip()
                if stripped.startswith("num_ctx"):
                    parts = stripped.split()
                    if len(parts) >= 2:
                        try:
                            num_ctx = int(parts[1])
                        except (ValueError, IndexError):
                            pass
                    break

            if num_ctx is not None:
                return num_ctx

            model_info = info.get("model_info", {})

            if isinstance(model_info, dict):
                arch = model_info.get("general.architecture", "")

                if arch:
                    context_key = f"{arch}.context_length"
                    context_length = model_info.get(context_key)
                    if context_length is not None:
                        try:
                            return int(context_length)
                        except (ValueError, TypeError):
                            pass

                context_length = model_info.get("general.context_length")
                if context_length is not None:
                    try:
                        return int(context_length)
                    except (ValueError, TypeError):
                        pass

                for key, value in model_info.items():
                    if "context_length" in str(key).lower() and value is not None:
                        try:
                            return int(value)
                        except (ValueError, TypeError):
                            continue

            elif isinstance(model_info, list):
                for item in model_info:
                    if not isinstance(item, dict):
                        continue
                    item_key = item.get("key")
                    item_value = item.get("value")

                    if item_key and "context_length" in str(item_key).lower() and item_value is not None:
                        try:
                            return int(item_value)
                        except (ValueError, TypeError):
                            continue

        except requests.exceptions.RequestException as e:
            ASCIIColors.warning(f"HTTP error fetching model info for '{model_name}': {e!s}")
        except Exception as e:
            ASCIIColors.warning(f"Error fetching model info for '{model_name}': {e!s}")

        return None

    def ps(self):
        """
        Lists running models in a standardized, flat format.

        This method corresponds to the /api/ps endpoint in the Ollama API. It retrieves
        the models currently loaded into memory and transforms the data into a simplified,
        flat list of dictionaries.

        Returns:
            list[dict]: A list of dictionaries, each representing a running model with a standardized set of keys.
                Returns an empty list if the client is not initialized or if an error occurs.
        """
        try:
            with self._client() as client:
                running_models_response = client.ps()

                models_list = running_models_response.get("models", [])
                standardized_models = []

                for model_data in models_list:
                    details = model_data.get("details", {})

                    size = model_data.get("size", 0)
                    size_vram = model_data.get("size_vram", 0)

                    gpu_usage = 0
                    cpu_usage = 0
                    if size > 0:
                        gpu_usage = min(100, (size_vram / size) * 100)
                        cpu_usage = max(0, 100 - gpu_usage)

                    flat_model_info = {
                        "model_name": model_data.get("name"),
                        "size": size,
                        "vram_size": size_vram,
                        "gpu_usage_percent": round(gpu_usage, 2),
                        "cpu_usage_percent": round(cpu_usage, 2),
                        "expires_at": model_data.get("expires_at"),
                        "parameters_size": details.get("parameter_size"),
                        "quantization_level": details.get("quantization_level"),
                        "parent_model": details.get("parent_model"),
                        "context_size": details.get("context_length"),
                    }
                    standardized_models.append(flat_model_info)

                return standardized_models

        except Exception as e:
            ASCIIColors.error(f"Failed to list running models from Ollama at {self.host_address}: {e!s}")
            return []


if __name__ == "__main__":
    full_streamed_text = ""

    def stream_callback(chunk: str, msg_type: int):
        global full_streamed_text
        full_streamed_text += chunk
        if len(full_streamed_text) > 100:
            print("\nStopping stream early for test.")
        return True

    ASCIIColors.yellow("Testing OllamaBinding...")

    ollama_host = "http://localhost:11434"
    test_model_name = "llama3"
    test_vision_model_name = "llava"

    try:
        ASCIIColors.cyan("\n--- Initializing Binding ---")
        binding = OllamaBinding(host_address=ollama_host, model_name=test_model_name)
        ASCIIColors.green("Binding initialized successfully.")
        ASCIIColors.info(f"Using Ollama client version: {pm.get_installed_version('ollama') if ollama else 'N/A'}")

        ASCIIColors.cyan("\n--- Listing Models ---")
        models = binding.list_models()
        if models:
            ASCIIColors.green(f"Found {len(models)} models. First 5:")
            for m in models[:5]:
                print(m)
        else:
            ASCIIColors.warning("No models found or failed to list models. Ensure Ollama is running and has models.")

        ASCIIColors.cyan(f"\n--- Setting model to: {test_model_name} ---")
        binding.load_model(test_model_name)

        ASCIIColors.cyan("\n--- Counting Tokens ---")
        sample_text = "Hello, world! This is a test."
        token_count = binding.count_tokens(sample_text)
        ASCIIColors.green(f"Token count for '{sample_text}': {token_count}")

        ASCIIColors.cyan("\n--- Tokenize/Detokenize ---")
        tokens = binding.tokenize(sample_text)
        ASCIIColors.green(f"Tokens for '{sample_text}': {tokens[:10]}...")
        detokenized_text = binding.detokenize(tokens)
        ASCIIColors.green(f"Detokenized text (may vary based on tokenization type): {detokenized_text}")

        ASCIIColors.cyan("\n--- Text Generation (Non-Streaming) ---")
        prompt_text = "Why is the sky blue?"
        ASCIIColors.info(f"Prompt: {prompt_text}")
        generated_text = binding.generate_text(prompt_text, n_predict=50, stream=False, think=False)
        if isinstance(generated_text, str):
            ASCIIColors.green(f"Generated text: {generated_text}")
        else:
            ASCIIColors.error(f"Generation failed: {generated_text}")

        ASCIIColors.cyan("\n--- Text Generation (Streaming) ---")
        full_streamed_text = ""
        ASCIIColors.info(f"Prompt: {prompt_text}")
        result = binding.generate_text(prompt_text, n_predict=100, stream=True, streaming_callback=stream_callback)
        print("\n--- End of Stream ---")
        if isinstance(result, str):
            ASCIIColors.green(f"Full streamed text: {result}")
        else:
            ASCIIColors.error(f"Streaming generation failed: {result}")

        ASCIIColors.cyan("\n--- Embeddings ---")
        try:
            embedding_text = "Lollms is a cool project."
            embedding_vector = binding.embed(embedding_text)
            ASCIIColors.green(f"Embedding for '{embedding_text}' (first 5 dims): {embedding_vector[:5]}...")
            ASCIIColors.info(f"Embedding vector dimension: {len(embedding_vector)}")
        except Exception as e:
            ASCIIColors.warning(f"Could not get embedding with '{binding.model_name}': {e!s}. Some models don't support /api/embeddings or may need to be specified.")
            ASCIIColors.warning("Try `ollama pull mxbai-embed-large` and set it as model for embedding.")

        dummy_image_path = "dummy_test_image.png"
        try:
            from PIL import Image, ImageDraw

            img = Image.new("RGB", (100, 30), color=("red"))
            d = ImageDraw.Draw(img)
            d.text((10, 10), "Hello", fill=("white"))
            img.save(dummy_image_path)
            ASCIIColors.info(f"Created dummy image: {dummy_image_path}")

            ASCIIColors.cyan(f"\n--- Vision Generation (using {test_vision_model_name}) ---")
            vision_model_exists = any(m["model_name"].startswith(test_vision_model_name) for m in models)
            if not vision_model_exists:
                ASCIIColors.warning(f"Vision model '{test_vision_model_name}' not found in pulled models. Skipping vision test.")
                ASCIIColors.warning(f"Try: `ollama pull {test_vision_model_name}`")
            else:
                binding.load_model(test_vision_model_name)
                vision_prompt = "What is written in this image?"
                ASCIIColors.info(f"Vision Prompt: {vision_prompt} with image {dummy_image_path}")

                vision_response = binding.generate_text(
                    prompt=vision_prompt,
                    images=[dummy_image_path],
                    n_predict=50,
                    stream=False,
                )
                if isinstance(vision_response, str):
                    ASCIIColors.green(f"Vision model response: {vision_response}")
                else:
                    ASCIIColors.error(f"Vision generation failed: {vision_response}")
        except ImportError:
            ASCIIColors.warning("Pillow library not found. Cannot create dummy image for vision test. `pip install Pillow`")
        except Exception as e:
            ASCIIColors.error(f"Error during vision test: {e!s}")
        finally:
            if os.path.exists(dummy_image_path):
                os.remove(dummy_image_path)

    except ConnectionRefusedError:
        ASCIIColors.error("Connection to Ollama server refused. Is Ollama running?")
    except ImportError as e:
        ASCIIColors.error(f"Import error: {e!s}. Make sure 'ollama' library is installed ('pip install ollama').")
    except Exception as e:
        ASCIIColors.error(f"An error occurred during testing: {e!s}")
        trace_exception(e)

    ASCIIColors.yellow("\nOllamaBinding test finished.")