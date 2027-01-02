"""
vLLM-Omni / MiniMax-H3 Self-Managed TTV binding for lollms_client.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import requests
from ascii_colors import ASCIIColors, trace_exception

from lollms_client.lollms_ttv_binding import LollmsTTVBinding

BindingName = "VllmOmniTTVBinding"

_TTV_ZOO: List[Dict[str, Any]] = [
    {
        "name": "MiniMax-H3-FL2VA-FP8",
        "hf_id": "ParisNeo/MiniMax-H3-FL2VA-FP8",
        "description": "Optimized FP8 pre-quantized MiniMax-H3 video model for single GPU (A100 40G)",
        "size": "~35-40 GB",
        "type": "t2va/fl2va",
        "link": "https://huggingface.co/ParisNeo/MiniMax-H3-FL2VA-FP8",
    },
    {
        "name": "MiniMax-H3-Original",
        "hf_id": "MiniMaxAI/MiniMax-H3",
        "description": "Original unquantized MiniMax-H3 multimodal base model",
        "size": "~100+ GB",
        "type": "t2va/fl2va",
        "link": "https://huggingface.co/MiniMaxAI/MiniMax-H3",
    },
]

_TERMINAL_SUCCESS = {"completed", "succeeded", "done"}
_TERMINAL_FAILURE = {"failed", "error", "cancelled", "canceled"}


class VllmOmniTTVBinding(LollmsTTVBinding):
    """Self-managed and remote vLLM-Omni Text-to-Video (TTV) binding for LoLLMs."""

    # vLLM-Omni MiniMax-H3 hard-codes output fps; any other value is a 400.
    FIXED_FPS = 24

    def __init__(
        self,
        server_mode: str = "remote",
        base_url: str = "http://localhost:8002",
        model: str = "ParisNeo/MiniMax-H3-FL2VA-FP8",
        api_key: Optional[str] = None,
        venv_path: str = "./venv_vllm_omni",
        models_dir: str = "./models/vllm_omni",
        gpus: str = "0",
        gpu_memory_utilization: float = 0.90,
        port: int = 8002,
        auto_start_server: bool = True,
        default_aspect_ratio: str = "16:9",
        default_duration: float = 4.0,
        default_fps: int = 24,
        timeout: int = 900,
        poll_interval: float = 5.0,
        use_async_jobs: bool = True,
        debug: bool = False,
        **kwargs,
    ):
        """Initialize the vLLM-Omni TTV binding and prepare local paths and HTTP session."""
        super().__init__(binding_name="vllm_omni_ttv", debug=debug, **kwargs)

        self.server_mode = server_mode.lower().strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

        self.venv_path = Path(venv_path).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.gpus = str(gpus)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.port = int(port)
        self.auto_start_server = auto_start_server

        self.default_aspect_ratio = default_aspect_ratio
        self.default_duration = float(default_duration)
        self.default_fps = int(default_fps)
        self.timeout = timeout
        self.poll_interval = float(poll_interval)
        self.use_async_jobs = bool(use_async_jobs)

        self.process: Optional[subprocess.Popen] = None

        self._session = requests.Session()
        if self.api_key:
            self._session.headers.update({"Authorization": f"Bearer {self.api_key}"})

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.debug = debug

    # ------------------------------------------------------------------
    # Environment & Server Management Methods
    # ------------------------------------------------------------------

    def get_python_executable(self) -> Path:
        """Returns the Python executable path within the configured venv."""
        if os.name == "nt":
            return self.venv_path / "Scripts" / "python.exe"
        return self.venv_path / "bin" / "python"

    def get_vllm_executable(self) -> Path:
        """Returns the vllm CLI executable path within the configured venv."""
        if os.name == "nt":
            return self.venv_path / "Scripts" / "vllm.exe"
        return self.venv_path / "bin" / "vllm"

    def health_check(self) -> bool:
        """Returns True if the server /health endpoint responds with HTTP 200."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def install_environment(self, **kwargs) -> Dict[str, Any]:
        """Creates the virtualenv and installs vllm and vllm-omni."""
        try:
            ASCIIColors.info(f"Creating virtual environment at {self.venv_path}...")
            subprocess.run([sys.executable, "-m", "venv", str(self.venv_path)], check=True)

            py_bin = self.get_python_executable()
            ASCIIColors.info("Upgrading pip and installing wheel/setuptools...")
            subprocess.run(
                [str(py_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
                check=True,
            )

            ASCIIColors.info("Installing vllm and vllm-omni packages...")
            subprocess.run(
                [str(py_bin), "-m", "pip", "install", "vllm>=0.32.0", "vllm-omni>=0.32.0", "huggingface_hub"],
                check=True,
            )

            return {"status": True, "message": f"Environment successfully initialized at {self.venv_path}"}
        except Exception as e:
            trace_exception(e)
            return {"status": False, "message": f"Environment installation failed: {str(e)}"}

    def start_server(self, **kwargs) -> Dict[str, Any]:
        """Launches the vLLM-Omni server process in managed mode."""
        if self.health_check():
            return {"status": True, "message": "Server is already running and healthy."}

        vllm_bin = self.get_vllm_executable()
        if not vllm_bin.exists():
            return {
                "status": False,
                "message": f"vLLM executable not found at {vllm_bin}. Run install_environment() first.",
            }

        local_model_path = self.models_dir / self.model.replace("/", "--")
        target_model = str(local_model_path) if local_model_path.exists() else self.model

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpus
        env["HF_HOME"] = str(self.models_dir)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("VLLM_RPC_TIMEOUT", "1200")

        host = "127.0.0.1" if os.name == "nt" else kwargs.get("host", "0.0.0.0")
        cmd = [
            str(vllm_bin),
            "serve",
            target_model,
            "--host",
            host,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--init-timeout",
            "1200",
            "--stage-init-timeout",
            "1200",
            "--omni",
            "--task-type",
            "fl2va",
            "--trust-remote-code",
            "--vae-use-slicing",
            "--vae-use-tiling",
            "--enable-layerwise-offload",
            "--cache-backend",
            "cache_dit",
        ]

        ASCIIColors.info(f"Starting managed vLLM-Omni server on GPUs [{self.gpus}] port {self.port}...")
        try:
            self.process = subprocess.Popen(cmd, env=env)

            deadline = time.monotonic() + float(kwargs.get("startup_timeout", 1200))
            while time.monotonic() < deadline:
                if self.health_check():
                    ASCIIColors.success("vLLM-Omni server successfully started and ready!")
                    return {"status": True, "message": "Server started successfully."}
                if self.process.poll() is not None:
                    return {
                        "status": False,
                        "message": f"Server process exited unexpectedly with code {self.process.returncode}.",
                    }
                time.sleep(3)

            return {"status": False, "message": "Timed out waiting for server to start."}
        except Exception as e:
            trace_exception(e)
            return {"status": False, "message": f"Failed to launch server: {e}"}

    def stop_server(self, **kwargs) -> Dict[str, Any]:
        """Stops the managed server process to free VRAM."""
        if self.process and self.process.poll() is None:
            ASCIIColors.info("Terminating managed vLLM-Omni server process...")
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            return {"status": True, "message": "Server process stopped."}
        return {"status": True, "message": "No active managed server process was running."}

    # ------------------------------------------------------------------
    # Model Pulling & Zoo
    # ------------------------------------------------------------------

    def pull_model(self, model_name: str, **kwargs) -> Dict[str, Any]:
        """Downloads model weights from Hugging Face into the configured models_dir."""
        try:
            from huggingface_hub import snapshot_download

            target_dir = self.models_dir / model_name.replace("/", "--")
            ASCIIColors.info(f"Downloading {model_name} into {target_dir}...")

            download_path = snapshot_download(
                repo_id=model_name,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
                ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
            )
            return {"status": True, "path": download_path, "message": f"Successfully pulled {model_name}"}
        except Exception as e:
            trace_exception(e)
            return {"status": False, "message": f"Failed to pull model: {str(e)}"}

    def install_model(self, model_name: str, **kwargs) -> Dict[str, Any]:
        """Alias for pull_model to satisfy the LoLLMs binding model-installation contract."""
        return self.pull_model(model_name, **kwargs)

    def get_zoo(self) -> List[Dict[str, Any]]:
        """Return metadata for curated MiniMax-H3 models in the TTV zoo."""
        return _TTV_ZOO

    def download_from_zoo(
        self, index: int, progress_callback: Optional[Callable[[dict], None]] = None
    ) -> Dict[str, Any]:
        """Download a zoo entry by index into the configured models directory."""
        if index < 0 or index >= len(_TTV_ZOO):
            return {"status": False, "message": f"Index {index} out of range"}
        entry = _TTV_ZOO[index]
        return self.pull_model(entry["hf_id"])

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _ensure_server_ready(self) -> None:
        """Auto-start the managed server if needed before issuing a generation request."""
        if self.server_mode == "managed" and self.auto_start_server and not self.health_check():
            res = self.start_server()
            if not res["status"]:
                raise RuntimeError(f"Managed server auto-start failed: {res['message']}")

    def _advertised_models(self) -> Optional[List[str]]:
        """Probe ``/v1/models``. Returns the id list, or None on failure."""
        try:
            resp = self._session.get(f"{self.base_url}/v1/models", timeout=5)
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return None

    def list_models(self, **kwargs) -> List[str]:
        """
        List the video models advertised by the running vLLM-Omni server.

        Implements the ``LollmsTTVBinding.list_models`` abstract contract by
        querying the OpenAI-compatible ``GET /v1/models`` endpoint. Returns an
        empty list when the server is unreachable or does not advertise models
        (rather than raising), so callers can gracefully fall back.
        """
        return self._advertised_models() or []

    def _model_field(self) -> Optional[str]:
        """
        Returns the model identifier to embed in the request body, or None to omit it.

        vLLM-Omni (like vLLM) typically serves exactly one model per instance and
        rejects requests whose ``model`` field does not match the launched model
        id verbatim (a local path vs. a HF repo id will always mismatch).

        Safety rules:
        - Managed mode: never send ``model``; the local process owns it.
        - Remote mode: only send ``model`` when the server actually advertises
          that exact id via ``GET /v1/models``. Otherwise omit it so a
          single-model deployment accepts the request. A failed probe leaves
          us on the safe side by omitting the field too.
        """
        if self.server_mode == "managed":
            return None
        if not self.model:
            return None
        advertised = self._advertised_models()
        if advertised is None:
            return None
        if self.model in advertised:
            return self.model
        if len(advertised) == 1:
            return advertised[0]
        ASCIIColors.warning(
            f"Model '{self.model}' is not advertised by {self.base_url}; "
            f"available: {advertised}. Omitting model field."
        )
        return None

    def _inject_model(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Attaches the resolved model field to a request payload, if any."""
        model_id = self._model_field()
        if model_id:
            data["model"] = model_id
        return data

    def _resolve_fps(self, fps: Optional[Union[int, float, str]]) -> int:
        """
        Resolve the output frame rate for MiniMax-H3.

        MiniMax-H3 in vLLM-Omni fixes output fps at exactly 24 and returns a 400
        for any other value. Callers upstream (UI presets, generic routers) often
        pass a different fps such as 12 or "24"; instead of failing we coerce to
        an int and override it with the model's fixed value.
        """
        if fps is None:
            return self.FIXED_FPS
        try:
            requested = int(float(fps))
        except (TypeError, ValueError):
            ASCIIColors.warning(
                f"Invalid fps value {fps!r}; forcing MiniMax-H3 fixed fps={self.FIXED_FPS}."
            )
            return self.FIXED_FPS
        if requested != self.FIXED_FPS:
            ASCIIColors.info(
                f"Overriding requested fps={requested} to MiniMax-H3 fixed fps={self.FIXED_FPS}."
            )
        return self.FIXED_FPS

    def _resolve_duration(
        self,
        duration: Optional[Union[float, int, str]] = None,
        num_frames: Optional[Union[int, float, str]] = None,
        fps: Optional[Union[int, float, str]] = None,
    ) -> float:
        """
        Resolve the clip length in seconds.

        MiniMax-H3 (like most vLLM-Omni video models) is driven by ``duration``,
        not by a frame count, so a caller that only knows the generic
        ``num_frames``/``fps`` contract would otherwise be silently ignored and
        every request would collapse to ``default_duration``.

        Precedence:
        1. explicit ``duration`` (seconds) — the native control.
        2. ``num_frames`` divided by the effective ``fps`` (which is normally
           pinned to the model's fixed value).
        3. ``default_duration``.
        """
        if duration is not None:
            try:
                seconds = float(duration)
            except (TypeError, ValueError):
                ASCIIColors.warning(
                    f"Invalid duration value {duration!r}; falling back to "
                    f"num_frames/fps then {self.default_duration}s."
                )
            else:
                if seconds > 0:
                    return seconds

        if num_frames is not None:
            try:
                frames = float(num_frames)
            except (TypeError, ValueError):
                ASCIIColors.warning(
                    f"Invalid num_frames value {num_frames!r}; using default "
                    f"{self.default_duration}s."
                )
                return float(self.default_duration)
            if frames > 0:
                effective_fps = float(self._resolve_fps(fps))
                seconds = frames / effective_fps
                ASCIIColors.info(
                    f"Derived duration={seconds:.2f}s from num_frames={int(frames)} "
                    f"@ {effective_fps:g} fps."
                )
                return seconds

        return float(self.default_duration)

    def _read_media_bytes(self, media: Union[bytes, str, Path]) -> bytes:
        """Normalize a media input (file path, raw bytes, or base64 str) to raw bytes."""
        if isinstance(media, bytes):
            return media
        if isinstance(media, Path):
            return media.read_bytes()
        if isinstance(media, str):
            path = Path(media)
            if path.exists():
                return path.read_bytes()
            return base64.b64decode(media)
        raise TypeError(f"Unsupported media type: {type(media)!r}")

    def _prepare_image_bytes(self, image: Union[bytes, str, Path]) -> bytes:
        """Normalize an image input into raw bytes."""
        return self._read_media_bytes(image)

    def _extract_error(self, resp: Optional[requests.Response]) -> str:
        """Extract a human-readable error message from an HTTP response."""
        if resp is None:
            return "no response"
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                if isinstance(payload.get("error"), dict):
                    return payload["error"].get("message") or json.dumps(payload["error"])
                if "detail" in payload:
                    return str(payload["detail"])
            return resp.text
        except Exception:
            return resp.text

    def _resolve_request_timeout(self, timeout: Optional[float] = None) -> Optional[float]:
        """
        Return the timeout (seconds) to use for a generation request.

        A per-request ``timeout`` kwarg overrides the binding-wide ``self.timeout``.
        ``None`` (or a value <= 0) means "no read cap": the request waits as long
        as the server keeps the connection open.
        """
        candidate = self.timeout if timeout is None else timeout
        if candidate is None:
            return None
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            ASCIIColors.warning(
                f"Invalid timeout value {candidate!r}; falling back to {self.timeout}s."
            )
            return self.timeout
        if value <= 0:
            return None
        return value

    def _log_curl_equivalent(
        self,
        method: str,
        url: str,
        data: Dict[str, Any],
        files: Optional[List[Tuple[str, Tuple[str, Any, str]]]] = None,
    ) -> None:
        """
        Log an equivalent ``curl`` command when debug mode is enabled.

        Mirrors scalar form fields and multipart file parts so a failing request
        can be reproduced verbatim outside the binding.
        """
        if not self.debug:
            return

        def _q(val: str) -> str:
            return '"' + val.replace("\\", "\\\\").replace('"', '\\"') + '"'

        parts = [f"curl -X {method}", _q(url)]
        for k, v in data.items():
            if isinstance(v, (dict, list)):
                v = json.dumps(v)
            parts.append(f"--form-string {_q(f'{k}={v}')}")
        for field_name, (filename, file_obj, content_type) in files or []:
            path_hint = getattr(file_obj, "name", None) or filename
            parts.append(f"-F {_q(f'{field_name}=@{path_hint};type={content_type}')}")
        ASCIIColors.info("vLLM-Omni request:\n" + " \\\n  ".join(parts))

    def _build_base_payload(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        duration: Optional[float] = None,
        fps: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 30,
        seed: Optional[int] = None,
        task: str = "t2va",
        extra_params: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        guidance_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build the multipart form payload shared by T2VA, FL2VA, and lipsync requests."""
        resolved_duration = self._resolve_duration(duration, num_frames, fps)
        resolved_ar = aspect_ratio or self.default_aspect_ratio

        merged_extra: Dict[str, Any] = {
            "task": task,
            "duration": resolved_duration,
        }
        if resolved_ar:
            merged_extra.setdefault("aspect_ratio", resolved_ar)
        if extra_params:
            merged_extra.update(extra_params)

        data: Dict[str, Any] = {
            "prompt": prompt,
            "fps": self._resolve_fps(fps),
            "duration": resolved_duration,
            "num_inference_steps": int(num_inference_steps),
            "extra_params": json.dumps(merged_extra),
        }
        if resolved_ar:
            data["aspect_ratio"] = resolved_ar
        if width is not None:
            data["width"] = int(width)
        if height is not None:
            data["height"] = int(height)
        if guidance_scale is not None:
            data["guidance_scale"] = float(guidance_scale)
        if negative_prompt:
            data["negative_prompt"] = negative_prompt
        if seed is not None and seed != -1:
            data["seed"] = int(seed)

        self._inject_model(data)
        return data

    def _close_handles(self, handles: Optional[List[Any]]) -> None:
        """Close any file handles opened for multipart uploads."""
        for h in handles or []:
            try:
                h.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Async Job Lifecycle + Sync Fallback
    # ------------------------------------------------------------------

    def submit_video_job(
        self,
        data: Dict[str, Any],
        files: Optional[List[Tuple[str, Tuple[str, Any, str]]]] = None,
        label: str = "generation",
    ) -> str:
        """Submit an async video job to ``POST /v1/videos`` and return the job id."""
        url = f"{self.base_url}/v1/videos"
        self._log_curl_equivalent("POST", url, data, files)
        try:
            resp = self._session.post(url, data=data, files=files or None, timeout=60)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"vLLM-Omni {label} submit failed [{resp.status_code}]: {self._extract_error(resp)}"
                )
            payload = resp.json()
            job_id = payload.get("id")
            if not job_id:
                raise RuntimeError(f"vLLM-Omni {label} response missing job id: {payload}")
            return str(job_id)
        except requests.RequestException as e:
            raise RuntimeError(f"vLLM-Omni {label} submit request failed: {e}") from e

    def wait_for_video_job(
        self,
        job_id: str,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        label: str = "generation",
    ) -> Dict[str, Any]:
        """Poll ``GET /v1/videos/{job_id}`` until a terminal status or timeout."""
        effective_timeout = self._resolve_request_timeout(timeout)
        interval = self.poll_interval if poll_interval is None else float(poll_interval)
        deadline = None if effective_timeout is None else (time.monotonic() + effective_timeout)
        started = time.monotonic()

        while True:
            try:
                resp = self._session.get(f"{self.base_url}/v1/videos/{job_id}", timeout=30)
            except requests.RequestException as e:
                if deadline is not None and time.monotonic() >= deadline:
                    raise RuntimeError(f"vLLM-Omni {label} poll timed out for {job_id}: {e}") from e
                time.sleep(interval)
                continue

            payload: Dict[str, Any] = {}
            try:
                payload = resp.json()
            except Exception:
                payload = {"raw": resp.text}

            status = str(payload.get("status") or payload.get("state") or "unknown").lower()

            if status in _TERMINAL_SUCCESS:
                return payload
            if status in _TERMINAL_FAILURE:
                err = payload.get("error")
                detail = err.get("message") if isinstance(err, dict) else (err or self._extract_error(resp))
                raise RuntimeError(f"vLLM-Omni {label} job {job_id} failed [{resp.status_code}]: {detail}")
            if resp.status_code == 404:
                raise RuntimeError(f"vLLM-Omni {label} job {job_id} not found (404).")
            if resp.status_code >= 500:
                raise RuntimeError(
                    f"vLLM-Omni {label} job {job_id} server error [{resp.status_code}]: {self._extract_error(resp)}"
                )

            if deadline is not None and time.monotonic() >= deadline:
                elapsed = time.monotonic() - started
                raise RuntimeError(
                    f"vLLM-Omni {label} job {job_id} timed out after {elapsed:.0f}s (status={status})."
                )
            time.sleep(interval)

    def download_video_content(
        self,
        job_id: str,
        variant: str = "video",
        timeout: Optional[float] = None,
        delete_after: bool = False,
    ) -> bytes:
        """Download output bytes from ``GET /v1/videos/{job_id}/content``."""
        effective_timeout = self._resolve_request_timeout(timeout)
        url = f"{self.base_url}/v1/videos/{job_id}/content"
        try:
            with self._session.get(
                url,
                params={"variant": variant},
                stream=True,
                timeout=effective_timeout,
            ) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"vLLM-Omni download failed [{resp.status_code}]: {self._extract_error(resp)}"
                    )
                buf = io.BytesIO()
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        buf.write(chunk)
                data = buf.getvalue()
                if not data:
                    raise RuntimeError(f"vLLM-Omni returned empty content for job {job_id}.")
                return data
        finally:
            if delete_after:
                try:
                    self._session.delete(f"{self.base_url}/v1/videos/{job_id}", timeout=10)
                except Exception:
                    pass

    def _post_sync(
        self,
        url: str,
        data: Dict[str, Any],
        files: Optional[List[Tuple[str, Tuple[str, Any, str]]]] = None,
        timeout: Optional[float] = None,
        label: str = "generation",
        open_files: Optional[List[Any]] = None,
    ) -> bytes:
        """
        POST to the vLLM-Omni sync video endpoint and return the mp4 bytes.

        Centralizes timeout resolution and turns transport failures into
        actionable ``RuntimeError``s.
        """
        effective_timeout = self._resolve_request_timeout(timeout)
        started = time.monotonic()
        try:
            resp = self._session.post(
                url,
                data=data,
                files=files or None,
                timeout=effective_timeout,
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"vLLM-Omni {label} failed [{resp.status_code}]: {self._extract_error(resp)}"
                )
            return resp.content
        except requests.Timeout as e:
            elapsed = time.monotonic() - started
            cap = "no cap" if effective_timeout is None else f"{effective_timeout:g}s"
            raise RuntimeError(
                f"vLLM-Omni {label} timed out after {elapsed:.0f}s (read timeout: {cap})."
            ) from e
        except requests.ConnectionError as e:
            raise RuntimeError(
                f"vLLM-Omni {label} could not reach {url!r}: {e}."
            ) from e
        except requests.RequestException as e:
            raise RuntimeError(f"vLLM-Omni {label} request failed: {e}") from e
        finally:
            self._close_handles(open_files)

    def _execute_generation(
        self,
        data: Dict[str, Any],
        files: Optional[List[Tuple[str, Tuple[str, Any, str]]]] = None,
        timeout: Optional[float] = None,
        label: str = "generation",
        open_files: Optional[List[Any]] = None,
        delete_after: bool = False,
    ) -> bytes:
        """Run async ``/v1/videos`` lifecycle by default, with ``/v1/videos/sync`` fallback."""
        self._ensure_server_ready()
        if not self.use_async_jobs:
            return self._post_sync(
                f"{self.base_url}/v1/videos/sync",
                data=data,
                files=files,
                timeout=timeout,
                label=label,
                open_files=open_files,
            )
        try:
            job_id = self.submit_video_job(data=data, files=files, label=label)
            self.wait_for_video_job(job_id=job_id, timeout=timeout, label=label)
            return self.download_video_content(job_id=job_id, timeout=timeout, delete_after=delete_after)
        finally:
            self._close_handles(open_files)

    # ------------------------------------------------------------------
    # Public Generation Methods
    # ------------------------------------------------------------------

    def generate_video(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        duration: Optional[float] = None,
        fps: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 30,
        seed: Optional[int] = None,
        task: str = "t2va",
        **kwargs,
    ) -> bytes:
        """Generate a video (and audio track when supported) from a text prompt."""
        data = self._build_base_payload(
            prompt=prompt,
            negative_prompt=negative_prompt,
            aspect_ratio=aspect_ratio,
            duration=duration,
            fps=fps,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            seed=seed,
            task=task,
            extra_params=kwargs.get("extra_params"),
            width=kwargs.get("width"),
            height=kwargs.get("height"),
            guidance_scale=kwargs.get("guidance_scale"),
        )
        return self._execute_generation(
            data=data,
            files=None,
            timeout=kwargs.get("timeout"),
            label="text-to-video",
            delete_after=bool(kwargs.get("delete_after", False)),
        )

    def generate_video_from_image(
        self,
        image: Union[bytes, str, Path],
        prompt: str = "",
        negative_prompt: Optional[str] = None,
        duration: Optional[float] = None,
        fps: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 30,
        seed: Optional[int] = None,
        **kwargs,
    ) -> bytes:
        """
        Image-to-video generation (I2V / FL2VA) from a single reference frame.

        The reference image is persisted to a real temp file and uploaded from a
        file handle so multipart parts carry a genuine on-disk filename.
        """
        image_bytes = self._prepare_image_bytes(image)
        data = self._build_base_payload(
            prompt=prompt,
            negative_prompt=negative_prompt,
            aspect_ratio=kwargs.get("aspect_ratio"),
            duration=duration,
            fps=fps,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            seed=seed,
            task="fl2va",
            extra_params=kwargs.get("extra_params"),
            width=kwargs.get("width"),
            height=kwargs.get("height"),
            guidance_scale=kwargs.get("guidance_scale"),
        )

        tmp_ref = tempfile.NamedTemporaryFile(prefix="vllm_omni_ref_", suffix=".png", delete=False)
        tmp_ref.write(image_bytes)
        tmp_ref.flush()
        tmp_ref.close()

        ref_handle = open(tmp_ref.name, "rb")
        files = [("input_reference", ("start_frame.png", ref_handle, "image/png"))]
        try:
            return self._execute_generation(
                data=data,
                files=files,
                timeout=kwargs.get("timeout"),
                label="image-to-video",
                open_files=[ref_handle],
                delete_after=bool(kwargs.get("delete_after", False)),
            )
        finally:
            try:
                os.unlink(tmp_ref.name)
            except OSError:
                pass

    def supports_lipsync(self) -> bool:
        """Return True because MiniMax-H3 supports audio-driven talking-head generation."""
        return True

    def supports_first_last_frame(self) -> bool:
        """Return True because MiniMax-H3 supports first/last-frame conditioning."""
        return True

    def generate_lipsync_video(
        self,
        image: Union[bytes, str, Path],
        audio: Union[bytes, str, Path],
        prompt: str = "",
        **kwargs,
    ) -> bytes:
        """Generate a lip-synced talking-head video from a portrait image and audio track."""
        image_bytes = self._read_media_bytes(image)
        audio_bytes = self._read_media_bytes(audio)

        image_ext = (kwargs.get("image_ext") or "png").lstrip(".")
        audio_ext = (kwargs.get("audio_ext") or "wav").lstrip(".")

        data = self._build_base_payload(
            prompt=prompt or "",
            negative_prompt=kwargs.get("negative_prompt"),
            aspect_ratio=kwargs.get("aspect_ratio"),
            duration=kwargs.get("duration"),
            fps=kwargs.get("fps"),
            num_frames=kwargs.get("num_frames"),
            num_inference_steps=int(kwargs.get("num_inference_steps", 30)),
            seed=kwargs.get("seed"),
            task="fl2va",
            extra_params=kwargs.get("extra_params"),
            width=kwargs.get("width"),
            height=kwargs.get("height"),
            guidance_scale=kwargs.get("guidance_scale"),
        )

        files = [
            ("image", (f"portrait.{image_ext}", io.BytesIO(image_bytes), f"image/{image_ext}")),
            ("audio", (f"voice.{audio_ext}", io.BytesIO(audio_bytes), f"audio/{audio_ext}")),
        ]

        return self._execute_generation(
            data=data,
            files=files,
            timeout=kwargs.get("timeout"),
            label="lipsync",
            delete_after=bool(kwargs.get("delete_after", False)),
        )

    def generate_video_first_and_last_frame(
        self,
        prompt: str,
        start_image: Union[bytes, str, Path],
        end_image: Union[bytes, str, Path],
        **kwargs,
    ) -> bytes:
        """Public alias for first/last-frame video generation delegating to the impl method."""
        negative_prompt = kwargs.pop("negative_prompt", None)
        return self.generate_video_first_and_last_frame_impl(
            prompt=prompt,
            start_image=start_image,
            end_image=end_image,
            negative_prompt=negative_prompt,
            **kwargs,
        )

    def generate_video_first_and_last_frame_impl(
        self,
        prompt: str,
        start_image: Union[bytes, str, Path],
        end_image: Union[bytes, str, Path],
        **kwargs,
    ) -> bytes:
        """Concrete FL2V implementation conditioning on start and end reference frames."""
        start_bytes = self._prepare_image_bytes(start_image)
        end_bytes = self._prepare_image_bytes(end_image)

        extra = {"frame_indices": [0, -1]}
        if kwargs.get("extra_params"):
            extra.update(kwargs["extra_params"])

        data = self._build_base_payload(
            prompt=prompt,
            negative_prompt=kwargs.get("negative_prompt"),
            aspect_ratio=kwargs.get("aspect_ratio"),
            duration=kwargs.get("duration"),
            fps=kwargs.get("fps"),
            num_frames=kwargs.get("num_frames"),
            num_inference_steps=int(kwargs.get("num_inference_steps", 30)),
            seed=kwargs.get("seed"),
            task="fl2va",
            extra_params=extra,
            width=kwargs.get("width"),
            height=kwargs.get("height"),
            guidance_scale=kwargs.get("guidance_scale"),
        )

        files = [
            ("input_references", ("start_frame.png", io.BytesIO(start_bytes), "image/png")),
            ("input_references", ("end_frame.png", io.BytesIO(end_bytes), "image/png")),
        ]

        return self._execute_generation(
            data=data,
            files=files,
            timeout=kwargs.get("timeout"),
            label="first-last-frame",
            delete_after=bool(kwargs.get("delete_after", False)),
        )