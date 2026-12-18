# lollms_client/llm_bindings/vllm/__init__.py
from __future__ import annotations

import atexit
import base64
import json
import math
import mimetypes
import os
import platform
import re
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pipmaster as pm

# Heavy dependencies are imported lazily inside __init__ / helper methods.
openai = None
psutil = None
requests = None
FileLock = None
hf_hub_download = None
snapshot_download = None
tiktoken = None
from ascii_colors import ASCIIColors, trace_exception

from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.lollms_types import ELF_COMPLETION_FORMAT, MSG_TYPE
from lollms_client.lollms_utilities import to_int, to_float, _convert_to_bool
from lollms_client.llm_bindings._tool_loop import (
    MAX_TOOL_ROUNDS,
    accumulate_streamed_tool_deltas,
    build_assistant_tool_calls_message,
    build_tool_call_callback_payloads,
    build_tool_result_messages,
    emit_callback_safe,
    extract_native_tool_calls,
    normalize_callback_result,
)


BindingName = "VLLMBinding"
# Default managed-models folder (relative to the client's system dir). Overridable
# via the ``models_folder`` parameter. Created lazily on first use.
DEFAULT_MODELS_FOLDER = "data/llm/vllm/models"


def get_free_port(start_port: int = 8000, max_port: int = 9000) -> int:
    """Finds an available TCP port on localhost."""
    for port in range(start_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port available for vLLM server in range.")


def _read_file_as_base64(path: Union[str, Path]) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _extract_markdown_path(s: str) -> str:
    s = s.strip()
    if s.startswith("[") and s.endswith(")"):
        lb, rb = s.find("["), s.find("]")
        if lb != -1 and rb != -1 and rb > lb:
            return s[lb + 1 : rb].strip()
    return s


def _guess_mime_from_name(name: str, default: str = "image/jpeg") -> str:
    mime, _ = mimetypes.guess_type(name)
    return mime or default


def _to_data_url(b64_str: str, mime: str) -> str:
    return f"data:{mime};base64,{b64_str}"


def normalize_image_input(img: Any, default_mime: str = "image/jpeg", glm_format: bool = False) -> Dict[str, Any]:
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
    def __init__(self, streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None):
        self.callback = streaming_callback
        self.in_dedicated_reasoning = False
        self.dedicated_reasoning_opened = False
        self.in_content_thinking = False
        self.buffer = ""
        self.output = ""

    def process_reasoning(self, reasoning: str) -> bool:
        if not reasoning:
            return True

        if not self.in_dedicated_reasoning:
            self.in_dedicated_reasoning = True
            self.dedicated_reasoning_opened = True
            open_tag = "<think>\n"
            self.output += open_tag
            if self.callback:
                if self.callback(open_tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
                    return False

        self.output += reasoning
        if self.callback:
            if self.callback(reasoning, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
                return False

        return True

    def _close_dedicated_reasoning(self) -> bool:
        if self.in_dedicated_reasoning:
            self.in_dedicated_reasoning = False
            close_tag = "\n</think>\n"
            self.output += close_tag
            if self.callback:
                if self.callback(close_tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
                    return False
        return True

    def process_content(self, content: str) -> bool:
        if not self._close_dedicated_reasoning():
            return False

        if not content:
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
                        if self.callback and self.callback(pre, MSG_TYPE.MSG_TYPE_CHUNK) is False:
                            return False

                    tag = m.group(0)
                    self.output += tag
                    self.in_content_thinking = True
                    if self.callback and self.callback(tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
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
                        if self.callback and self.callback(text, MSG_TYPE.MSG_TYPE_CHUNK) is False:
                            return False
                    break
            else:
                m = close_tag_re.search(text)
                if m:
                    thought_part = text[:m.start()]
                    if thought_part:
                        self.output += thought_part
                        if self.callback and self.callback(thought_part, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
                            return False

                    tag = m.group(0)
                    self.output += tag
                    self.in_content_thinking = False
                    self.dedicated_reasoning_opened = True
                    if self.callback and self.callback(tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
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
                        if self.callback and self.callback(text, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK) is False:
                            return False
                    break

        return True

    def flush(self) -> str:
        self._close_dedicated_reasoning()

        if self.buffer:
            msg_type = MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK if self.in_content_thinking else MSG_TYPE.MSG_TYPE_CHUNK
            self.output += self.buffer
            if self.callback:
                self.callback(self.buffer, msg_type)
            self.buffer = ""

        if self.in_content_thinking:
            self.in_content_thinking = False
            close_tag = "\n</think>\n"
            self.output += close_tag
            if self.callback:
                self.callback(close_tag, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK)

        return self.output


class VLLMBinding(LollmsLLMBinding):
    """
    High-performance vLLM binding with multi-process server mutualization and recipe presets.
    """

    def __init__(self, **kwargs):
        super().__init__(BindingName, **kwargs)

        # Lazy dependency installation/import
        global openai, psutil, requests, FileLock, hf_hub_download, snapshot_download
        pm.ensure_packages([
            "openai", "filelock", "requests", "psutil", "tqdm", "huggingface_hub"
        ])
        import openai as _openai
        import psutil as _psutil
        import requests as _requests
        from filelock import FileLock as _FileLock
        from huggingface_hub import hf_hub_download as _hf_hub_download, snapshot_download as _snapshot_download
        openai = _openai
        psutil = _psutil
        requests = _requests
        FileLock = _FileLock
        hf_hub_download = _hf_hub_download
        snapshot_download = _snapshot_download

        # ── 1. Apply Preset if specified ──────────────────────────────────────
        self.preset_name = kwargs.get("preset")
        effective_kwargs = self._load_preset_defaults(self.preset_name)
        effective_kwargs.update({k: v for k, v in kwargs.items() if v is not None})

        self.config = effective_kwargs

        # ── Deployment mode ───────────────────────────────────────────────────
        # "managed"  : the binding owns the models folder and lazily spawns local
        #              vLLM server daemons (one per profile) on demand.
        # "external" : the binding only connects to a pre-existing vLLM service
        #              reachable via ``host_address`` (no local spawning).
        raw_mode = str(effective_kwargs.get("deployment_mode") or "managed").strip().lower()
        if raw_mode in ("external", "remote", "connect", "client"):
            self.deployment_mode = "external"
        else:
            self.deployment_mode = "managed"
        self.managed_mode = self.deployment_mode == "managed"

        # For external mode, ``host_address`` (full base URL) takes precedence.
        self.host_address = str(effective_kwargs.get("host_address") or "").strip()

        self.model_name = effective_kwargs.get("model_name")
        self.host = effective_kwargs.get("host", "127.0.0.1")
        self.port = effective_kwargs.get("port")
        self.tensor_parallel_size = effective_kwargs.get("tensor_parallel_size")
        self.pipeline_parallel_size = effective_kwargs.get("pipeline_parallel_size")
        self.gpu_memory_utilization = effective_kwargs.get("gpu_memory_utilization", 0.90)
        self.quantization = effective_kwargs.get("quantization")
        self.dtype = effective_kwargs.get("dtype", "auto")
        self.max_model_len = effective_kwargs.get("max_model_len")
        self.kv_cache_dtype = effective_kwargs.get("kv_cache_dtype")
        self.block_size = effective_kwargs.get("block_size")
        self.enable_prefix_caching = effective_kwargs.get("enable_prefix_caching")
        self.enable_chunked_prefill = effective_kwargs.get("enable_chunked_prefill")
        self.max_num_batched_tokens = effective_kwargs.get("max_num_batched_tokens")
        self.max_num_seqs = effective_kwargs.get("max_num_seqs")
        self.speculative_config = effective_kwargs.get("speculative_config")
        self.tool_call_parser = effective_kwargs.get("tool_call_parser")
        self.reasoning_parser = effective_kwargs.get("reasoning_parser")
        self.enable_expert_parallel = effective_kwargs.get("enable_expert_parallel")
        self.cpu_offload_gb = effective_kwargs.get("cpu_offload_gb")
        self.trust_remote_code = effective_kwargs.get("trust_remote_code")
        self.enforce_eager = effective_kwargs.get("enforce_eager")

        # ── Per-model launch settings (mirroring the vllm_for_linux launchers) ──
        # max_model_len may be given as the literal "auto" (the reference scripts
        # use MAX_MODEL_LEN=auto). Normalize it to None so the flag is omitted and
        # vLLM derives the context window from the model config.
        if isinstance(self.max_model_len, str) and self.max_model_len.strip().lower() == "auto":
            self.max_model_len = None
        self.served_model_name = effective_kwargs.get("served_model_name")
        self.tokenizer_mode = effective_kwargs.get("tokenizer_mode")
        self.config_format = effective_kwargs.get("config_format")
        self.load_format = effective_kwargs.get("load_format")
        self.default_chat_template_kwargs = effective_kwargs.get("default_chat_template_kwargs")
        self.disable_custom_all_reduce = effective_kwargs.get("disable_custom_all_reduce")
        self.enable_auto_tool_choice = effective_kwargs.get("enable_auto_tool_choice", False)
        self.limit_mm_per_prompt = effective_kwargs.get("limit_mm_per_prompt")
        self.generation_config = effective_kwargs.get("generation_config")
        self.cuda_visible_devices = effective_kwargs.get("cuda_visible_devices")
        self.extra_server_args = self._coerce_extra_server_args(effective_kwargs.get("extra_server_args"))
        self.server_env_vars = self._coerce_env_vars(effective_kwargs.get("server_env_vars"))

        # ── Run the vLLM daemon (and pipmaster installs) inside a specific venv ──
        # When set, daemons are launched with that venv's interpreter and package
        # installs go through pipmaster's venv-targeted PackageManager instead of
        # the current process' sys.executable.
        raw_venv_path = effective_kwargs.get("venv_path")
        self.venv_path: Optional[Path] = None
        if isinstance(raw_venv_path, (str, Path)) and str(raw_venv_path).strip():
            self.venv_path = self.resolve_system_path(str(raw_venv_path).strip())

        self.idle_timeout = to_float(effective_kwargs.get("idle_timeout"), 600.0)
        if self.idle_timeout is None:
            self.idle_timeout = 600.0
        self.max_active_models = to_int(effective_kwargs.get("max_active_models"), 1)
        if self.max_active_models is None:
            self.max_active_models = 1

        self.glm_image_embedding = bool(effective_kwargs.get("glm_image_embedding", False))
        self.video_enabled = bool(effective_kwargs.get("video_enabled", False))

        raw_efforts = effective_kwargs.get("supported_reasoning_efforts")
        if isinstance(raw_efforts, str) and raw_efforts.strip():
            self.supported_reasoning_efforts = [s.strip() for s in raw_efforts.split(",") if s.strip()]
        elif isinstance(raw_efforts, list):
            self.supported_reasoning_efforts = raw_efforts
        else:
            default_efforts = ["low", "high", "max"] if self.glm_image_embedding else ["low", "medium", "high"]
            self.supported_reasoning_efforts = default_efforts

        raw_models_folder = effective_kwargs.get("models_folder") or DEFAULT_MODELS_FOLDER
        self.models_folder = self.resolve_system_path(raw_models_folder)
        self.models_folder.mkdir(parents=True, exist_ok=True)
        self.servers_dir = self.models_folder / "servers"
        self.servers_dir.mkdir(parents=True, exist_ok=True)

        self.global_lock_path = self.models_folder / "global_vllm_manager.lock"

        self.client: Optional[openai.OpenAI] = None
        self.active_server_info: Optional[Dict[str, Any]] = None

        # ── Background idle watchdog ─────────────────────────────────────────
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_stop = threading.Event()
        if self.managed_mode and self.idle_timeout > 0:
            self._start_watchdog()

        # Lazy loading: in managed mode a model is only spawned on first use or
        # when ``auto_start_server`` is explicitly requested.
        if self.model_name and kwargs.get("auto_start_server", False):
            self.load_model(self.model_name)
        elif self.deployment_mode == "external" and self.host_address:
            self._attach_external_service()

        atexit.register(self.cleanup_client_registration)

    @staticmethod
    def _coerce_extra_server_args(raw: Any) -> List[str]:
        """Normalizes ``extra_server_args`` (string or list) into a flat CLI-token list."""
        if raw is None:
            return []
        if isinstance(raw, str):
            return shlex.split(raw) if raw.strip() else []
        if isinstance(raw, (list, tuple)):
            tokens: List[str] = []
            for item in raw:
                s = str(item).strip()
                if s:
                    tokens.append(s)
            return tokens
        return [str(raw)]

    @staticmethod
    def _coerce_env_vars(raw: Any) -> Dict[str, str]:
        """Normalizes ``server_env_vars`` (dict or "K=V" lines) into a string→string map."""
        if raw is None:
            return {}
        if isinstance(raw, dict):
            return {
                str(k): str(v)
                for k, v in raw.items()
                if k is not None and v is not None
            }
        if isinstance(raw, str):
            env: Dict[str, str] = {}
            for line in raw.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                if key:
                    env[key] = value.strip()
            return env
        return {}

    def _get_venv_python(self) -> Optional[str]:
        """Returns the interpreter path of ``venv_path`` when configured, else None."""
        if self.venv_path is None:
            return None
        if platform.system() == "Windows":
            candidate = self.venv_path / "Scripts" / "python.exe"
        else:
            candidate = self.venv_path / "bin" / "python"
        if candidate.exists():
            return str(candidate)
        return None

    def _get_launch_python(self) -> str:
        """Interpreter used to spawn the vLLM daemon (venv python if configured, else current)."""
        venv_python = self._get_venv_python()
        if venv_python:
            return venv_python
        if self.venv_path is not None:
            ASCIIColors.warning(
                f"[vLLM] Configured venv_path '{self.venv_path}' has no python interpreter; "
                "falling back to the current interpreter."
            )
        return sys.executable

    def _build_server_env(self) -> Dict[str, str]:
        """Builds the environment for the daemon process: inherited env + per-model overrides."""
        env = dict(os.environ)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if self.cuda_visible_devices is not None:
            devices = str(self.cuda_visible_devices).strip()
            if devices:
                env["CUDA_VISIBLE_DEVICES"] = devices
        env.update(self.server_env_vars)
        return env

    @staticmethod
    def _load_preset_defaults(preset_id: Optional[str]) -> Dict[str, Any]:
        """Loads preset configuration parameters from description.yaml."""
        if not preset_id:
            return {}
        try:
            import yaml
            desc_file = Path(__file__).parent / "description.yaml"
            if desc_file.exists():
                with open(desc_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    presets = data.get("presets", [])
                    for p in presets:
                        if p.get("id") == preset_id:
                            ASCIIColors.info(f"[vLLM Preset] Loaded recipe '{p.get('title')}'")
                            return dict(p.get("parameters", {}))
        except Exception as e:
            ASCIIColors.warning(f"Could not load vLLM preset '{preset_id}': {e}")
        return {}

    def _get_registry_file(self, model_name: str) -> Path:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "__", model_name)
        return self.servers_dir / f"{safe_name}.json"

    def _write_registry_atomic(self, model_name: str, data: Dict[str, Any]) -> None:
        """Writes a registry JSON atomically (temp file + rename)."""
        reg_file = self._get_registry_file(model_name)
        tmp = reg_file.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            tmp.replace(reg_file)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def _touch_registry(self, model_name: str) -> None:
        """Refreshes the registry mtime so the LRU/idle logic sees recent use."""
        try:
            self._get_registry_file(model_name).touch()
        except Exception:
            pass

    def _health_ok(self, host: str, port: int, timeout: float = 1.5) -> bool:
        try:
            r = requests.get(f"http://{host}:{port}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def _get_server_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Returns the live registry info for *model_name* or ``None`` (cleans stale)."""
        reg_file = self._get_registry_file(model_name)
        if not reg_file.exists():
            return None
        try:
            with open(reg_file, "r", encoding="utf-8") as f:
                info = json.load(f)
            pid = info.get("pid")
            port = info.get("port")
            host = info.get("host", "127.0.0.1")
            if pid and psutil.pid_exists(pid) and port and self._health_ok(host, port):
                return info
            reg_file.unlink(missing_ok=True)
        except Exception:
            reg_file.unlink(missing_ok=True)
        return None

    def _iter_live_servers(self) -> List[Tuple[Path, Dict[str, Any]]]:
        """Returns [(registry_path, info)] for every live server, purging stale ones."""
        live: List[Tuple[Path, Dict[str, Any]]] = []
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                with open(rf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                pid = data.get("pid")
                port = data.get("port")
                host = data.get("host", "127.0.0.1")
                if pid and psutil.pid_exists(pid) and port and self._health_ok(host, port):
                    live.append((rf, data))
                else:
                    rf.unlink(missing_ok=True)
            except Exception:
                rf.unlink(missing_ok=True)
        return live

    def _kill_server(self, model_name: str, info: Dict[str, Any]) -> None:
        """Terminates a server process and removes its registry entry."""
        pid = info.get("pid")
        ASCIIColors.info(f"[vLLM Mutualization] Stopping server '{model_name}' (PID {pid})...")
        try:
            proc = psutil.Process(pid)
            proc.terminate()
            proc.wait(timeout=10)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            try:
                psutil.Process(pid).kill()
            except Exception:
                pass
        except Exception as e:
            ASCIIColors.warning(f"Error terminating PID {pid}: {e}")
        self._get_registry_file(model_name).unlink(missing_ok=True)

    def _ensure_capacity_locked(self) -> None:
        """Called while holding the global lock: evicts LRU models when the cap is reached."""
        if self.max_active_models is not None and self.max_active_models < 0:
            return  # unlimited
        live = self._iter_live_servers()
        cap = self.max_active_models or 1
        if len(live) < cap:
            return
        # Evict Least-Recently-Used (oldest registry mtime) until under the cap.
        live.sort(key=lambda item: item[0].stat().st_mtime)
        victims = live[: len(live) - cap + 1]
        for rf, info in victims:
            lru_name = info.get("model_name") or rf.stem
            ASCIIColors.warning(
                f"[vLLM Capacity] Cap ({cap}) reached — evicting LRU model '{lru_name}'."
            )
            self._kill_server(lru_name, info)
            if self.model_name == lru_name:
                self.client = None
                self.active_server_info = None

    def _start_watchdog(self) -> None:
        """Starts a daemon thread that unloads idle servers."""
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="vllm-idle-watchdog"
        )
        self._watchdog_thread.start()
        ASCIIColors.info(f"[vLLM] Idle-timeout watchdog started (timeout={self.idle_timeout}s).")

    def _watchdog_loop(self) -> None:
        check_interval = max(10.0, self.idle_timeout / 4.0)
        while not self._watchdog_stop.wait(timeout=check_interval):
            try:
                self._evict_idle_servers()
            except Exception:
                pass

    def _evict_idle_servers(self) -> None:
        """Terminates any server whose registry mtime is older than idle_timeout."""
        now = time.time()
        for rf, info in self._iter_live_servers():
            try:
                mtime = rf.stat().st_mtime
                if now - mtime > self.idle_timeout:
                    mname = info.get("model_name") or rf.stem
                    ASCIIColors.info(
                        f"[vLLM Idle] Evicting '{mname}' (idle {now - mtime:.0f}s > {self.idle_timeout}s)."
                    )
                    self._kill_server(mname, info)
                    if self.model_name == mname:
                        self.client = None
                        self.active_server_info = None
            except Exception:
                pass

    def _attach_external_service(self) -> None:
        """Attaches to an external vLLM OpenAI-compatible service via host_address."""
        base = self.host_address.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        info = {
            "model_name": self.model_name,
            "url": base,
            "external": True,
            "host": self.host_address,
        }
        self.active_server_info = info
        self.client = openai.OpenAI(base_url=base, api_key="EMPTY")
        ASCIIColors.success(f"[vLLM External] Connected to external vLLM service at {base}.")

    def _build_server_command(self, model_name: str, port: int, served_model_name: Optional[str] = None) -> List[str]:
        """
        Builds the vLLM OpenAI-compatible server command line.
        CRITICAL: All arguments with None, empty string, or False boolean values are filtered out.
        """
        cmd: List[str] = [
            self._get_launch_python(), "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model_name),
            "--host", str(self.host),
            "--port", str(port),
        ]
        if served_model_name:
            cmd.extend(["--served-model-name", str(served_model_name)])
        elif self.served_model_name:
            cmd.extend(["--served-model-name", str(self.served_model_name)])

        def _add_arg(flag: str, val: Any) -> None:
            if val is None:
                return
            if isinstance(val, bool):
                if val is True:
                    cmd.append(flag)
            elif isinstance(val, (int, float)):
                cmd.extend([flag, str(val)])
            elif isinstance(val, (dict, list)):
                cmd.extend([flag, json.dumps(val)])
            else:
                s_val = str(val).strip()
                if s_val and s_val.lower() not in ("null", "none"):
                    cmd.extend([flag, s_val])

        _add_arg("--tensor-parallel-size", self.tensor_parallel_size)
        _add_arg("--pipeline-parallel-size", self.pipeline_parallel_size)
        _add_arg("--gpu-memory-utilization", self.gpu_memory_utilization)
        _add_arg("--dtype", self.dtype if self.dtype and self.dtype != "auto" else None)
        _add_arg("--quantization", self.quantization)
        _add_arg("--max-model-len", self.max_model_len)
        _add_arg("--kv-cache-dtype", self.kv_cache_dtype if self.kv_cache_dtype and self.kv_cache_dtype != "auto" else None)
        _add_arg("--block-size", self.block_size)
        _add_arg("--enable-prefix-caching", self.enable_prefix_caching)
        _add_arg("--enable-chunked-prefill", self.enable_chunked_prefill)
        _add_arg("--max-num-batched-tokens", self.max_num_batched_tokens)
        _add_arg("--max-num-seqs", self.max_num_seqs)
        _add_arg("--speculative-config", self.speculative_config)
        _add_arg("--tool-call-parser", self.tool_call_parser)
        _add_arg("--reasoning-parser", self.reasoning_parser)
        _add_arg("--enable-expert-parallel", self.enable_expert_parallel)
        _add_arg("--cpu-offload-gb", self.cpu_offload_gb)
        _add_arg("--trust-remote-code", self.trust_remote_code)
        _add_arg("--enforce-eager", self.enforce_eager)
        _add_arg("--tokenizer-mode", self.tokenizer_mode)
        _add_arg("--config-format", self.config_format)
        _add_arg("--load-format", self.load_format)
        _add_arg("--default-chat-template-kwargs", self.default_chat_template_kwargs)
        _add_arg("--disable-custom-all-reduce", self.disable_custom_all_reduce)
        _add_arg("--enable-auto-tool-choice", self.enable_auto_tool_choice)
        _add_arg("--limit-mm-per-prompt", self.limit_mm_per_prompt)
        _add_arg("--generation-config", self.generation_config)

        # Verbatim operator-supplied CLI tokens escape hatch (last, so they win).
        if self.extra_server_args:
            cmd.extend(self.extra_server_args)

        return cmd

    def _spawn_server_daemon(self, model_name: str, port: int, registry_key: Optional[str] = None) -> Tuple[int, str]:
        key = registry_key or model_name
        cmd = self._build_server_command(model_name, port, served_model_name=key)

        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "__", key)
        log_path = self.servers_dir / f"{safe_name}.log"
        log_f = open(log_path, "w", encoding="utf-8")

        popen_kwargs: Dict[str, Any] = {
            "stdout": log_f,
            "stderr": subprocess.STDOUT,
            "env": self._build_server_env(),
        }
        if platform.system() == "Windows":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        ASCIIColors.info(f"[vLLM Mutualization] Spawning daemon for '{model_name}' on port {port}...")
        ASCIIColors.info(f"Command: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, **popen_kwargs)

        deadline = time.time() + 300
        while time.time() < deadline:
            if proc.poll() is not None:
                log_f.close()
                err_snippet = ""
                if log_path.exists():
                    try:
                        err_snippet = log_path.read_text(encoding="utf-8", errors="ignore")[-1000:]
                    except Exception:
                        pass
                raise RuntimeError(
                    f"vLLM server exited prematurely with code {proc.returncode}.\nLog snippet:\n{err_snippet}"
                )
            try:
                r = requests.get(f"http://{self.host}:{port}/health", timeout=1.0)
                if r.status_code == 200:
                    log_f.close()
                    url = f"http://{self.host}:{port}/v1"
                    return proc.pid, url
            except Exception:
                pass
            time.sleep(1.0)

        proc.terminate()
        log_f.close()
        raise TimeoutError(f"vLLM server for '{model_name}' did not become ready within 300 seconds.")

    def _resolve_model_reference(self, model_name: str) -> str:
        """
        Resolves a model identifier to a concrete path when it lives in the
        managed models folder; otherwise returns it unchanged (allowing HF repo
        IDs to be passed straight through to vLLM).
        """
        candidate = self.models_folder / model_name
        if candidate.exists():
            return str(candidate)
        candidate2 = self.models_folder / model_name.replace("/", "__")
        if candidate2.exists():
            return str(candidate2)
        return model_name

    def load_model(self, model_name: str) -> bool:
        """
        Thread- and process-safe lazy loader.

        In *managed* mode: attaches to an already-running shared server for this
        model, or evicts the LRU model (respecting ``max_active_models``) and
        spawns a new daemon.  In *external* mode: simply points the client at the
        configured ``host_address``.
        """
        self.models_folder.mkdir(parents=True, exist_ok=True)

        if self.deployment_mode == "external":
            self.model_name = model_name or self.model_name
            self._attach_external_service()
            return True

        lock = FileLock(str(self.global_lock_path), timeout=360)
        with lock:
            info = self._get_server_info(model_name)
            my_pid = os.getpid()

            if info:
                clients = info.get("clients", [])
                if my_pid not in clients:
                    clients.append(my_pid)
                info["clients"] = clients
                info["last_used"] = time.time()
                self._write_registry_atomic(model_name, info)
                self._touch_registry(model_name)

                self.active_server_info = info
                self.model_name = model_name
                self.client = openai.OpenAI(base_url=info["url"], api_key="EMPTY")
                ASCIIColors.success(f"[vLLM Mutualization] Attached to existing shared vLLM server on port {info['port']} (PID {info['pid']}).")
                return True

            # Capacity guard: evict LRU before spawning a new daemon.
            self._ensure_capacity_locked()

            port = self.port or get_free_port()
            resolved_ref = self._resolve_model_reference(model_name)
            pid, url = self._spawn_server_daemon(resolved_ref, port, registry_key=model_name)

            info = {
                "model_name": model_name,
                "model_ref": resolved_ref,
                "pid": pid,
                "port": port,
                "host": self.host,
                "url": url,
                "clients": [my_pid],
                "started_at": time.time(),
                "last_used": time.time(),
            }
            self._write_registry_atomic(model_name, info)

            self.active_server_info = info
            self.model_name = model_name
            self.client = openai.OpenAI(base_url=url, api_key="EMPTY")
            ASCIIColors.success(f"[vLLM Mutualization] New shared vLLM server initialized on port {port} (PID {pid}).")
            return True

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        target = model_name or self.model_name
        if not target:
            return False

        if self.deployment_mode == "external":
            # Nothing local to terminate; just detach the client.
            if target == self.model_name:
                self.client = None
                self.active_server_info = None
            return True

        lock = FileLock(str(self.global_lock_path), timeout=60)
        with lock:
            info = self._get_server_info(target)
            if not info:
                return False

            my_pid = os.getpid()
            clients = [c for c in info.get("clients", []) if c != my_pid and psutil.pid_exists(c)]

            if clients:
                info["clients"] = clients
                self._write_registry_atomic(target, info)
                ASCIIColors.info(f"[vLLM Mutualization] Disconnected from server '{target}' (other clients still active: {clients}).")
                return True

            self._kill_server(target, info)
            if target == self.model_name:
                self.client = None
                self.active_server_info = None
            return True

    def cleanup_client_registration(self):
        self._watchdog_stop.set()
        if self.model_name:
            try:
                self.unload_model(self.model_name)
            except Exception:
                pass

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
        reasoning_effort: Optional[str] = "low",
        reasoning_summary: Optional[str] = "auto",
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        execute_tool_loop: bool = False,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generate text from a single prompt.

        ``tools`` / ``tool_choice`` are forwarded to the server verbatim
        (OpenAI Chat Completions schema). The server is the sole authority
        for tool parsing: it emits native ``tool_calls`` in the OpenAI wire
        format and the binding forwards them to the consumer via the
        streaming callback's ``meta`` dict as ``{"tool_call_id": ...,
        "tool_name": ..., "parameters": {...}}`` events.

        Caller-side loop control: set ``execute_tool_loop=True`` to have the
        binding re-prompt the model every time the callback returns
        ``{"tool_results": [{"tool_call_id": ..., "content": ...}]}``. When
        ``execute_tool_loop`` is left at its default (``False``), this
        method makes a SINGLE request per call and returns the assistant
        text (possibly with ``tool_calls`` recorded on ``self._last_tool_calls``
        for the caller to inspect).

        No client-side DSML filtering is applied; if the server leaks
        markup into ``content``, it is returned as-is so the caller can
        decide how to handle it.
        """
        if not self.client:
            raise RuntimeError("vLLM model server is not loaded. Call load_model() first.")

        messages = self._prompt_to_messages(prompt, images, videos, system_prompt, split, user_keyword, ai_keyword)
        return self._run_chat_round(
            messages,
            n_predict=n_predict,
            stream=stream,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            streaming_callback=streaming_callback,
            think=think,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            execute_tool_loop=execute_tool_loop,
        )

    def generate_from_messages(
        self,
        messages: List[Dict],
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        streaming_callback: Optional[Callable[[str, MSG_TYPE], None]] = None,
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = "low",
        reasoning_summary: Optional[str] = "auto",
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        execute_tool_loop: bool = True,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generate text from a full OpenAI-style message list.

        ``tools`` uses the OpenAI Chat Completions schema and is forwarded to
        the vLLM server verbatim. The server (with ``--tool-call-parser``) is
        the sole authority on tool-call parsing: it emits native
        ``tool_calls`` in the wire format.

        When tools are provided and the callback returns
        ``{"tool_results": [{"tool_call_id": ..., "content": ...}]}``, the
        binding appends the assistant tool-call turn + ``role="tool"``
        messages and re-invokes the model (bounded by ``MAX_TOOL_ROUNDS``).
        Set ``execute_tool_loop=False`` to make a single request and let the
        caller drive the loop manually.

        Callback contract::

            True / None                       → continue (backward compat)
            False                             → abort
            {"tool_results": [
                {"tool_call_id": "...", "content": "..."}
            ]}                                → append and re-invoke
        """
        if not self.client:
            raise RuntimeError("vLLM model server is not loaded. Call load_model() first.")

        def normalize_msg(msg: Dict) -> Dict:
            role = msg.get("role", "user")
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
                    elif item.get("type") in ("image_url", "input_image"):
                        val = item.get("image_url")
                        if isinstance(val, dict):
                            val = val.get("url") or val.get("base64")
                        if isinstance(val, str) and val:
                            images.append(val)
                    elif item.get("type") in ("video_url", "video"):
                        val = item.get("video_url")
                        if isinstance(val, dict):
                            val = val.get("url")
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
                openai_content.append(normalize_image_input(img, glm_format=self.glm_image_embedding))
            for vid in videos:
                openai_content.append(normalize_video_input(vid))
            return {"role": role, "content": openai_content}

        vllm_messages = [normalize_msg(m) for m in messages]
        effort = self.get_effective_reasoning_effort(think=think, reasoning_effort=reasoning_effort)

        params: Dict[str, Any] = {
            "model": self.model_name,
            "messages": vllm_messages,
            "max_tokens": n_predict or 2048,
            "temperature": temperature if temperature is not None else 0.7,
            "top_p": top_p if top_p is not None else 0.95,
            "stream": stream if stream is not None else (streaming_callback is not None),
        }
        if seed is not None:
            params["seed"] = seed

        if effort is not None and not self.glm_image_embedding:
            params.setdefault("extra_body", {}).setdefault("chat_template_kwargs", {})["enable_thinking"] = True

        raw_tools = kwargs.get("tools")
        if raw_tools and isinstance(raw_tools, list):
            params["tools"] = raw_tools
            params["tool_choice"] = "auto"

        output = ""
        try:
            if params["stream"]:
                handler = _StreamThinkingHandler(streaming_callback)
                res = self.client.chat.completions.create(**params)
                for chunk in res:
                    if self.is_cancelled():
                        break
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    r_text = extract_reasoning(delta)
                    c_text = getattr(delta, "content", None)
                    if r_text:
                        if not handler.process_reasoning(r_text):
                            break
                        continue
                    if c_text:
                        if not handler.process_content(c_text):
                            break
                output = handler.flush()
            else:
                res = self.client.chat.completions.create(**params)
                msg_obj = res.choices[0].message
                r_text = extract_reasoning(msg_obj)
                c_text = msg_obj.content or ""
                if r_text and not c_text.strip().startswith(("<think>", "<thinking>")):
                    output = f"<think>\n{r_text}\n</think>\n{c_text}"
                else:
                    output = c_text
        except Exception as e:
            trace_exception(e)
            return {"status": "error", "message": f"vLLM API error: {e}"}

        return output

    def _get_tiktoken(self):
        global tiktoken
        if tiktoken is None:
            pm.ensure_packages(["tiktoken"])
            import tiktoken as _tiktoken
            tiktoken = _tiktoken
        return tiktoken

    def tokenize(self, text: str) -> List[int]:
        if not text:
            return []
        try:
            if self.active_server_info:
                url = f"http://127.0.0.1:{self.active_server_info['port']}/tokenize"
                r = requests.post(url, json={"model": self.model_name, "prompt": text}, timeout=10)
                if r.status_code == 200:
                    return r.json().get("tokens", [])
        except Exception:
            pass
        return list(self._get_tiktoken().get_encoding("cl100k_base").encode(text))

    def detokenize(self, tokens: List[int]) -> str:
        if not tokens:
            return ""
        try:
            if self.active_server_info:
                url = f"http://127.0.0.1:{self.active_server_info['port']}/detokenize"
                r = requests.post(url, json={"model": self.model_name, "tokens": tokens}, timeout=10)
                if r.status_code == 200:
                    return r.json().get("prompt", "")
        except Exception:
            pass
        return self._get_tiktoken().get_encoding("cl100k_base").decode(tokens)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    def embed(self, text: str | list[str], **kwargs) -> list:
        if not self.client:
            raise RuntimeError("vLLM server is not loaded.")
        input_texts = [text] if isinstance(text, str) else text
        res = self.client.embeddings.create(model=self.model_name, input=input_texts)
        embeddings = [item.embedding for item in res.data]
        return embeddings[0] if isinstance(text, str) else embeddings

    def list_models(self) -> List[Dict[str, Any]]:
        """
        Lists available models.

        * Managed mode scans ``models_folder`` on disk (each sub-directory is a
          downloaded model, e.g. a Hugging Face snapshot) and enriches entries
          with live running-status from the registry.  A vLLM-served model is
          considered "running" when a matching daemon is healthy.
        * External mode queries the remote ``/v1/models`` endpoint.
        """
        if self.deployment_mode == "external":
            models: List[Dict[str, Any]] = []
            if self.client:
                try:
                    res = self.client.models.list()
                    for m in res.data:
                        models.append({
                            "model_name": m.id,
                            "owned_by": "vllm-external",
                            "running": True,
                            "url": self.active_server_info.get("url") if self.active_server_info else None,
                        })
                except Exception:
                    pass
            return models

        models = []
        running: Dict[str, Dict[str, Any]] = {}
        for rf, info in self._iter_live_servers():
            running[info.get("model_name") or rf.stem] = info

        if not self.models_folder.exists():
            return models

        folder_names: set[str] = set()
        for entry in sorted(self.models_folder.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name in ("servers",):
                continue
            # A downloaded model directory must contain a config.json (HF snapshot).
            if not (entry / "config.json").exists():
                continue
            folder_names.add(entry.name)
            info = running.get(entry.name)
            item: Dict[str, Any] = {
                "model_name": entry.name,
                "owned_by": "local",
                "running": info is not None,
                "path": str(entry),
            }
            if info:
                item["server_port"] = info.get("port")
                item["server_pid"] = info.get("pid")
                item["server_url"] = info.get("url")
            models.append(item)

        # Include daemons whose model_name is not a local folder (e.g. HF repo IDs).
        for name, info in running.items():
            if name not in folder_names:
                models.append({
                    "model_name": name,
                    "owned_by": "vllm",
                    "running": True,
                    "server_port": info.get("port"),
                    "server_pid": info.get("pid"),
                    "server_url": info.get("url"),
                })
        return models

    def get_model_info(self) -> dict:
        return {
            "name": "vLLM",
            "deployment_mode": self.deployment_mode,
            "model_name": self.model_name,
            "models_folder": str(self.models_folder),
            "host": self.host,
            "host_address": self.host_address,
            "port": self.port,
            "max_active_models": self.max_active_models,
            "idle_timeout": self.idle_timeout,
            "active_server": self.active_server_info,
        }

    # ── Resource management contract ────────────────────────────────────────
    def is_local(self) -> bool:
        return self.deployment_mode == "managed"

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        target = model_name or self.model_name
        if not target:
            return False
        if self.deployment_mode == "external":
            return self.client is not None
        return self._get_server_info(target) is not None

    def has_active_resources(self) -> bool:
        if self.client is not None and self.active_server_info is not None:
            return True
        if self.deployment_mode == "managed":
            return bool(self._iter_live_servers())
        return False

    def get_loaded_models(self) -> List[str]:
        if self.deployment_mode == "external":
            return [self.model_name] if self.model_name and self.client is not None else []
        return [info.get("model_name") for _, info in self._iter_live_servers() if info.get("model_name")]

    def install_model(self, model_name: str, **kwargs) -> dict:
        """Downloads a Hugging Face model snapshot into the managed models folder."""
        return self.pull_model(
            repo_id=model_name,
            local_name=kwargs.get("local_name"),
            progress_callback=kwargs.get("progress_callback"),
        )

    def pull_model(
        self,
        repo_id: str,
        local_name: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        revision: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Downloads a full model snapshot from Hugging Face into ``models_folder``.

        The model is stored under ``local_name`` (defaults to the repo id with
        ``/`` replaced by ``__``) so :meth:`list_models` and :meth:`load_model`
        can address it by folder name.
        """
        def _report(status: str, msg: str, percent: int = 0) -> None:
            ASCIIColors.info(f"[vLLM Download] {msg}")
            if progress_callback:
                progress_callback({"status": status, "message": msg, "completed": percent, "total": 100})

        folder_name = local_name or repo_id.replace("/", "__")
        target_dir = self.models_folder / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        _report("starting", f"Downloading '{repo_id}' into {target_dir}...", 5)
        try:
            # ``local_dir_use_symlinks`` was removed in huggingface_hub >= 0.23;
            # passing it now raises/warns. omitting it uses the modern default.
            path = snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                revision=revision,
            )
            _report("success", f"Model '{repo_id}' ready at {path}.", 100)
            return {"status": True, "message": f"Model installed at {path}", "path": str(path), "model_name": folder_name}
        except Exception as e:
            trace_exception(e)
            _report("error", f"Download failed: {e}", 0)
            return {"status": False, "message": str(e)}

    def get_zoo(self) -> Dict[str, Any]:
        """Returns the model zoo catalog declared under description.yaml commands."""
        try:
            import yaml
            desc_file = Path(__file__).parent / "description.yaml"
            if not desc_file.exists():
                return {"models": {}}
            with open(desc_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for cmd in data.get("commands", []):
                zoo = cmd.get("zoo")
                if isinstance(zoo, dict) and zoo:
                    return zoo
        except Exception as e:
            ASCIIColors.warning(f"Could not load vLLM model zoo: {e}")
        return {"models": {}}

    def download_from_zoo(
        self,
        index: int,
        progress_callback: Optional[Callable[[dict], None]] = None,
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Downloads the ``index``-th variant from the model zoo catalog."""
        catalog = self.get_zoo()
        models = catalog.get("models", {}) if isinstance(catalog, dict) else {}
        if not models:
            return {"status": False, "message": "Model zoo is empty or unavailable."}

        if model_id is None:
            model_id = next(iter(models))
        model_entry = models.get(model_id)
        if not isinstance(model_entry, dict):
            return {"status": False, "message": f"Unknown model id '{model_id}'."}

        variants = model_entry.get("variants") or []
        if not isinstance(variants, list) or not (0 <= index < len(variants)):
            return {"status": False, "message": "Index out of bounds."}

        variant = variants[index]
        repo = model_entry.get("repo")
        local_name = variant.get("local_name") or model_entry.get("local_name")
        if not repo:
            return {"status": False, "message": "Zoo entry missing repo."}

        return self.pull_model(
            repo_id=repo,
            local_name=local_name,
            progress_callback=progress_callback,
        )

    def ps(self) -> List[Dict[str, Any]]:
        """Returns currently running server daemons with process resource stats."""
        results: List[Dict[str, Any]] = []
        for rf, data in self._iter_live_servers():
            try:
                pid = data.get("pid")
                proc = psutil.Process(pid)
                mem = proc.memory_info()
                results.append({
                    "model_name": data.get("model_name"),
                    "pid": pid,
                    "port": data.get("port"),
                    "url": data.get("url"),
                    "clients": data.get("clients", []),
                    "rss_mb": round(mem.rss / 1024 / 1024, 1),
                    "vms_mb": round(mem.vms / 1024 / 1024, 1),
                    "started_at": data.get("started_at"),
                    "last_used": data.get("last_used"),
                })
            except Exception:
                pass
        return results

    # ──────────────────────────────────────────────────────────────────────────
    # Installation & Update Commands
    # ──────────────────────────────────────────────────────────────────────────

    def install_vllm(
        self,
        force: bool = False,
        cuda_version: str = "auto",
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Installs vLLM into the Python environment.
        Supports automatic CUDA backend selection using uv or pip.
        """
        def report(status: str, msg: str, percent: int = 0):
            ASCIIColors.info(f"[vLLM Installer] {msg}")
            if progress_callback:
                progress_callback({"status": status, "message": msg, "completed": percent, "total": 100})

        report("starting", "Detecting platform environment...", 10)
        sys_plat = platform.system()

        if sys_plat == "Windows":
            msg = (
                "Native Windows is not officially supported by vLLM. "
                "Please run vLLM inside WSL 2 (Ubuntu) with 'uv pip install vllm --torch-backend=auto', "
                "or connect to a remote vLLM instance using the host_address parameter."
            )
            report("error", msg, 0)
            return {"status": False, "message": msg}

        # When a dedicated venv is configured, delegate installation to pipmaster's
        # venv-targeted PackageManager instead of shelling out to uv/pip.
        if self.venv_path is not None:
            return self._install_vllm_via_pipmaster(
                venv_path=str(self.venv_path),
                force=force,
                cuda_version=cuda_version,
                report=report,
                progress_callback=progress_callback,
            )

        # Check if already installed and not forced
        if not force:
            try:
                import vllm
                v_ver = getattr(vllm, "__version__", "unknown")
                msg = f"vLLM is already installed (version {v_ver}). Use force=True to re-install."
                report("success", msg, 100)
                return {"status": True, "message": msg}
            except ImportError:
                pass

        installer_cmd = self._build_installer_command(force=force, cuda_version=cuda_version, python_exe=sys.executable)
        return self._run_installer_command(installer_cmd, report, progress_callback, "installing")

    @staticmethod
    def _build_installer_command(
        force: bool,
        cuda_version: str,
        python_exe: str,
    ) -> List[str]:
        """Builds the uv/pip install command for vLLM for the given interpreter."""
        has_uv = shutil.which("uv") is not None
        if has_uv:
            cmd = ["uv", "pip", "install", "vllm"]
            if cuda_version:
                cmd.append(f"--torch-backend={cuda_version}")
        else:
            cmd = [python_exe, "-m", "pip", "install", "vllm"]
            if force:
                cmd.append("--force-reinstall")
        return cmd

    def _run_installer_command(
        self,
        cmd: List[str],
        report: Callable[[str, str, int], None],
        progress_callback: Optional[Callable[[dict], None]],
        verb: str,
    ) -> Dict[str, Any]:
        """Runs a package-manager command, streaming progress lines to the callback."""
        report("working", f"Executing: {' '.join(cmd)}", 40)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                line_str = line.strip()
                if line_str and progress_callback:
                    progress_callback({"status": verb, "message": line_str, "completed": 60, "total": 100})

            proc.wait()
            if proc.returncode == 0:
                msg = f"vLLM successfully {verb}."
                report("success", msg, 100)
                return {"status": True, "message": msg}
            err_msg = f"Package command failed with exit code {proc.returncode}."
            report("error", err_msg, 0)
            return {"status": False, "message": err_msg}
        except Exception as e:
            trace_exception(e)
            report("error", f"Package command failed: {e}", 0)
            return {"status": False, "message": str(e)}

    def _install_vllm_via_pipmaster(
        self,
        venv_path: str,
        force: bool,
        cuda_version: str,
        report: Callable[[str, str, int], None],
        progress_callback: Optional[Callable[[dict], None]],
    ) -> Dict[str, Any]:
        """Installs vLLM into a dedicated venv using pipmaster's venv API."""
        report("working", f"Using pipmaster to target venv: {venv_path}", 25)
        try:
            pm_venv = pm.get_pip_manager_with_venv(venv_path, create_if_not_exist=False)
            if not force and pm_venv.is_installed("vllm"):
                ver = pm_venv.get_installed_version("vllm")
                msg = f"vLLM is already installed in venv (version {ver}). Use force=True to re-install."
                report("success", msg, 100)
                return {"status": True, "message": msg}

            extra_args: List[str] = []
            if cuda_version and cuda_version != "auto":
                extra_args.append(f"--torch-backend={cuda_version}")
            if progress_callback:
                progress_callback({"status": "installing", "message": f"Installing vLLM into {venv_path}...", "completed": 40, "total": 100})

            success = pm_venv.install(
                "vllm",
                force_reinstall=force,
                upgrade=True,
                extra_args=extra_args or None,
            )
            if success:
                msg = "vLLM successfully installed into venv."
                report("success", msg, 100)
                return {"status": True, "message": msg}
            err = "pipmaster failed to install vLLM into the configured venv."
            report("error", err, 0)
            return {"status": False, "message": err}
        except Exception as e:
            trace_exception(e)
            report("error", f"pipmaster installation failed: {e}", 0)
            return {"status": False, "message": str(e)}

    def update(self, progress_callback: Optional[Callable[[dict], None]] = None, **kwargs) -> Dict[str, Any]:
        """
        Terminates running vLLM daemon servers and upgrades vLLM to the latest release.
        """
        def report(status: str, msg: str, percent: int = 0):
            ASCIIColors.info(f"[vLLM Update] {msg}")
            if progress_callback:
                progress_callback({"status": status, "message": msg, "completed": percent, "total": 100})

        report("stopping", "Stopping all active vLLM daemons before update...", 10)
        if self.model_name:
            self.unload_model(self.model_name)

        # Evict all running servers
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                with open(rf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                m_name = data.get("model_name")
                if m_name:
                    self.unload_model(m_name)
            except Exception:
                rf.unlink(missing_ok=True)

        time.sleep(1.5)

        if self.venv_path is not None:
            try:
                pm_venv = pm.get_pip_manager_with_venv(str(self.venv_path), create_if_not_exist=False)
                if pm_venv.install("vllm", upgrade=True):
                    report("success", "vLLM successfully updated in venv.", 100)
                    return {"status": True, "message": "vLLM updated successfully."}
                msg = "pipmaster failed to update vLLM in the configured venv."
                report("error", msg, 0)
                return {"status": False, "message": msg}
            except Exception as e:
                trace_exception(e)
                report("error", f"Update failed: {e}", 0)
                return {"status": False, "message": str(e)}

        has_uv = shutil.which("uv") is not None
        cmd = ["uv", "pip", "install", "-U", "vllm"] if has_uv else [sys.executable, "-m", "pip", "install", "--upgrade", "vllm"]
        return self._run_installer_command(cmd, report, progress_callback, "updated")

    def update_vllm(self, *args, **kwargs) -> Dict[str, Any]:
        """Alias for update command."""
        return self.update(*args, **kwargs)