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
from typing import Any, Callable, Dict, List, Optional, Union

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


class VllmOmniTTVBinding(LollmsTTVBinding):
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
        debug: bool = False,
        **kwargs,
    ):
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
        self.default_duration = default_duration
        self.default_fps = default_fps
        self.timeout = timeout

        self.process: Optional[subprocess.Popen] = None

        self._session = requests.Session()
        if self.api_key:
            self._session.headers.update({"Authorization": f"Bearer {self.api_key}"})

        # Ensure directories exist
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

    def install_environment(self, **kwargs) -> Dict[str, Any]:
        """Creates the virtualenv and installs vllm and vllm-omni."""
        try:
            ASCIIColors.info(f"Creating virtual environment at {self.venv_path}...")
            subprocess.run([sys.executable, "-m", "venv", str(self.venv_path)], check=True)

            py_bin = self.get_python_executable()
            ASCIIColors.info("Upgrading pip and installing wheel/setuptools...")
            subprocess.run([str(py_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], check=True)

            ASCIIColors.info("Installing vllm and vllm-omni packages...")
            subprocess.run([str(py_bin), "-m", "pip", "install", "vllm>=0.32.0", "vllm-omni>=0.32.0", "huggingface_hub"], check=True)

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
            return {"status": False, "message": f"vLLM executable not found at {vllm_bin}. Run install_environment() first."}

        # Select model source: local directory if downloaded, or HF repo ID
        local_model_path = self.models_dir / self.model.replace("/", "--")
        target_model = str(local_model_path) if local_model_path.exists() else self.model

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpus
        env["HF_HOME"] = str(self.models_dir)

        cmd = [
            str(vllm_bin), "serve", target_model,
            "--host", "0.0.0.1" if os.name != "nt" else "127.0.0.1",
            "--port", str(self.port),
            "--tensor-parallel-size", "1",
            "--max-model-len", "4096",
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--init-timeout", "1200",
            "--stage-init-timeout", "1200",
            "--omni",
            "--task-type", "fl2va",
            "--trust-remote-code",
            "--vae-use-slicing",
            "--vae-use-tiling",
            "--enable-layerwise-offload",
            "--cache-backend", "cache_dit",
        ]

        ASCIIColors.info(f"Starting managed vLLM-Omni server on GPUs [{self.gpus}] port {self.port}...")
        try:
            self.process = subprocess.Popen(cmd, env=env)
            
            # Wait for server readiness
            start_time = time.time()
            while time.time() - start_time < 300:
                if self.health_check():
                    ASCIIColors.success("vLLM-Omni server successfully started and ready!")
                    return {"status": True, "message": "Server started successfully."}
                if self.process.poll() is not None:
                    return {"status": False, "message": f"Server process exited unexpectedly with code {self.process.returncode}."}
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
                local_dir=target_dir,
                ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
            )
            return {"status": True, "path": download_path, "message": f"Successfully pulled {model_name}"}
        except Exception as e:
            trace_exception(e)
            return {"status": False, "message": f"Failed to pull model: {str(e)}"}

    def install_model(self, model_name: str, **kwargs) -> Dict[str, Any]:
        return self.pull_model(model_name, **kwargs)

    def get_zoo(self) -> List[Dict[str, Any]]:
        return _TTV_ZOO

    def download_from_zoo(self, index: int, progress_callback: Optional[Callable[[dict], None]] = None) -> Dict[str, Any]:
        if index < 0 or index >= len(_TTV_ZOO):
            return {"status": False, "message": f"Index {index} out of range"}
        entry = _TTV_ZOO[index]
        return self.pull_model(entry["hf_id"])

    # ------------------------------------------------------------------
    # Generation Logic
    # ------------------------------------------------------------------

    def _ensure_server_ready(self):
        if self.server_mode == "managed" and self.auto_start_server and not self.health_check():
            res = self.start_server()
            if not res["status"]:
                raise RuntimeError(f"Managed server auto-start failed: {res['message']}")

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
            # Could not probe the server: do not risk a hard 400 mismatch.
            return None
        if self.model in advertised:
            return self.model
        if len(advertised) == 1:
            # Single-model deployment under a different id (e.g. a local path).
            return advertised[0]
        ASCIIColors.warning(
            f"Model '{self.model}' is not advertised by {self.base_url}; "
            f"available: {advertised}. Omitting model field."
        )
        return None

    def _advertised_models(self) -> Optional[List[str]]:
        """Probe ``/v1/models``. Returns the id list, or None on failure."""
        try:
            resp = self._session.get(f"{self.base_url}/v1/models", timeout=5)
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return None

    def _inject_model(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Attaches the resolved model field to a request payload, if any."""
        model_id = self._model_field()
        if model_id:
            data["model"] = model_id
        return data

    def _log_curl_equivalent(
        self,
        url: str,
        data: Dict[str, Any],
        files: Optional[List[Any]] = None,
    ) -> None:
        """
        Logs the equivalent ``curl -F ...`` command for the request being issued.

        This mirrors the exact fields, multipart file parts (field name, filename,
        content type) and scalar form fields sent to the server so a failing
        request can be reproduced verbatim outside the binding.
        """
        def _shell_quote(value: str) -> str:
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'

        parts: List[str] = [
            "curl -X POST",
            _shell_quote(url),
        ]

        for key, value in data.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value)
            # curl -F treats @ prefixes specially; use --form-string for raw
            # scalar values (prompt text, JSON blobs) to stay byte-exact.
            parts.append(
                f"--form-string {_shell_quote(f'{key}={value}')}"
            )

        for field_name, file_spec in files or []:
            filename, file_obj, content_type = file_spec
            # Prefer the real on-disk path so the logged command is replayable.
            path_hint = getattr(file_obj, "name", None) or filename
            parts.append(
                "-F "
                + _shell_quote(f"{field_name}=@{path_hint};type={content_type}")
            )

        parts.append(f"--max-time {self.timeout}")
        parts.append("-o output.mp4")

        ASCIIColors.info("vLLM-Omni request (curl equivalent):\n" + " \\\n  ".join(parts))
        print("vLLM-Omni CURL EQUIVALENT >>> " + " ".join(parts), flush=True)


    # vLLM-Omni MiniMax-H3 hard-codes output fps; any other value is a 400.
    FIXED_FPS = 24

    def _resolve_fps(self, fps: Optional[Union[int, float, str]]) -> int:
        """
        MiniMax-H3 in vLLM-Omni fixes output fps at exactly 24 and returns a 400
        for any other value. Callers upstream (UI presets, generic routers) often
        pass a different fps such as 12 or "24"; instead of failing we coerce to
        an int and silently override it with the model's fixed value.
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

        # Derive seconds from a frame count. The divisor must be the fps the
        # model will actually render with, not the caller's request.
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

    def _prepare_image_bytes(self, image: Union[bytes, str, Path]) -> bytes:
        if isinstance(image, (str, Path)):
            path = Path(image)
            if path.exists():
                return path.read_bytes()
            return base64.b64decode(image)
        return image

    # ------------------------------------------------------------------
    # Shared sync-request plumbing (long-running renders)
    # ------------------------------------------------------------------

    def _resolve_request_timeout(self, timeout: Optional[float] = None) -> Optional[float]:
        """
        Return the timeout (seconds) to use for a generation request.

        A per-request ``timeout`` kwarg overrides the binding-wide ``self.timeout``.
        ``None`` (or a value <= 0) means "no read cap": the request waits as long
        as the server keeps the connection open. Video renders routinely exceed
        five minutes on big models/step counts, so the sync endpoint must not be
        silently cut off by a small default.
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

    def _post_sync(
        self,
        url: str,
        data: Dict[str, Any],
        files: Optional[List[Any]] = None,
        timeout: Optional[float] = None,
        label: str = "generation",
        open_files: Optional[List[Any]] = None,
    ) -> bytes:
        """
        POST to the vLLM-Omni sync video endpoint and return the mp4 bytes.

        Centralizes timeout resolution and turns transport failures into
        actionable ``RuntimeError``s instead of leaking raw
        ``requests.exceptions.ReadTimeout`` tracebacks out of the binding.

        ``open_files`` is an optional list of file handles the caller opened for
        the multipart upload; they are closed here once the request finishes.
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
            resp.raise_for_status()
            return resp.content
        except requests.HTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            detail = self._extract_error(e.response) if e.response is not None else str(e)
            raise RuntimeError(
                f"vLLM-Omni {label} failed [{status}]: {detail}"
            ) from e
        except requests.Timeout as e:
            elapsed = time.monotonic() - started
            cap = "no cap" if effective_timeout is None else f"{effective_timeout:g}s"
            raise RuntimeError(
                f"vLLM-Omni {label} timed out after {elapsed:.0f}s "
                f"(read timeout: {cap}). The server is still rendering or the "
                f"request is heavier than the configured timeout allows. "
                f"Raise the binding 'timeout' (or pass a per-request timeout, "
                f"e.g. timeout=1800) and retry."
            ) from e
        except requests.ConnectionError as e:
            raise RuntimeError(
                f"vLLM-Omni {label} could not reach {url!r}: {e}. "
                f"Check that the vLLM-Omni server is running and reachable."
            ) from e
        except requests.RequestException as e:
            raise RuntimeError(f"vLLM-Omni {label} request failed: {e}") from e
        finally:
            for handle in open_files or []:
                try:
                    handle.close()
                except Exception:
                    pass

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
        print(f"[VllmOmniTTVBinding.generate_video] ENTERED (TEXT-ONLY path, task={task})", flush=True)
        self._ensure_server_ready()

        data: Dict[str, Any] = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio or self.default_aspect_ratio,
            "fps": self._resolve_fps(fps),
            "num_inference_steps": num_inference_steps,
        }
        self._inject_model(data)
        if negative_prompt:
            data["negative_prompt"] = negative_prompt
        if seed is not None and seed != -1:
            data["seed"] = seed

        # Num_frames is accepted as an alternative way of expressing length: the
        # LoLLMS /videos API exposes num_frames+fps, while this binding's native
        # control is duration. Without the fallback every request collapsed to
        # default_duration (4s), whatever the caller asked for.
        resolved_duration = self._resolve_duration(duration, num_frames, fps)

        data["duration"] = resolved_duration

        # The extra_params copy is retained: MiniMax-H3 reads its task/duration
        # hints from there, and it keeps backend-specific knobs in one blob.
        extra_params = {
            "task": task,
            "duration": resolved_duration,
        }
        extra_params.update(kwargs.get("extra_params", {}))
        data["extra_params"] = json.dumps(extra_params)

        url = f"{self.base_url}/v1/videos/sync"
        self._log_curl_equivalent(url, data, None)

        return self._post_sync(
            url,
            data,
            timeout=kwargs.get("timeout"),
            label="text-to-video",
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
        file handle, mirroring ``-F "input_reference=@frame.png;type=image/png"``:
        the server keys on multipart parts that carry a genuine on-disk filename.
        """
        print(
            f"[VllmOmniTTVBinding.generate_video_from_image] ENTERED "
            f"(image input type={type(image).__name__})",
            flush=True,
        )
        self._ensure_server_ready()

        image_bytes = self._prepare_image_bytes(image)
        print(
            f"[VllmOmniTTVBinding.generate_video_from_image] image_bytes length={len(image_bytes)} "
            f"first8={image_bytes[:8]!r}",
            flush=True,
        )
        data: Dict[str, Any] = {
            "prompt": prompt,
            "fps": self._resolve_fps(fps),
            "num_inference_steps": num_inference_steps,
        }
        self._inject_model(data)
        if negative_prompt:
            data["negative_prompt"] = negative_prompt
        if seed is not None and seed != -1:
            data["seed"] = seed

        resolved_duration = self._resolve_duration(duration, num_frames, fps)

        data["duration"] = resolved_duration

        extra_params: Dict[str, Any] = {
            "task": "fl2va",
            "duration": resolved_duration,
        }
        extra_params.update(kwargs.get("extra_params", {}))
        data["extra_params"] = json.dumps(extra_params)

        url = f"{self.base_url}/v1/videos/sync"

        tmp_ref = tempfile.NamedTemporaryFile(
            prefix="vllm_omni_ref_", suffix=".png", delete=False
        )
        tmp_ref.write(image_bytes)
        tmp_ref.flush()
        tmp_ref.close()

        self._log_curl_equivalent(
            url,
            data,
            [("input_reference", ("start_frame.png", tmp_ref, "image/png"))],
        )

        try:
            ref_handle = open(tmp_ref.name, "rb")
            files = [("input_reference", ("start_frame.png", ref_handle, "image/png"))]
            return self._post_sync(
                url,
                data,
                files=files,
                timeout=kwargs.get("timeout"),
                label="image-to-video",
                open_files=[ref_handle],
            )
        finally:
            try:
                os.unlink(tmp_ref.name)
            except OSError:
                pass



    # ------------------------------------------------------------------
    # Optional capabilities (lipsync + first/last frame)
    # ------------------------------------------------------------------

    def supports_lipsync(self) -> bool:
        # MiniMax-H3 supports audio-driven talking-head generation (FL2VA task).
        return True

    def supports_first_last_frame(self) -> bool:
        # MiniMax-H3 supports first/last-frame conditioning via frame_indices [0, -1].
        return True

    def _read_media_bytes(self, media: Union[bytes, str, Path]) -> bytes:
        """Normalize a MediaInput (path, raw bytes, or base64 str) to raw bytes."""
        if isinstance(media, bytes):
            return media
        if isinstance(media, Path):
            return media.read_bytes()
        if isinstance(media, str):
            path = Path(media)
            if path.exists():
                return path.read_bytes()
            # Fall back to base64-decoding strings that aren't real filesystem paths.
            return base64.b64decode(media)
        raise TypeError(f"Unsupported media type: {type(media)!r}")

    def _extract_error(self, resp: requests.Response) -> str:
        try:
            return resp.json().get("detail", resp.text)
        except Exception:
            return resp.text

    def generate_lipsync_video(
        self,
        image: Union[bytes, str, Path],
        audio: Union[bytes, str, Path],
        prompt: str = "",
        **kwargs,
    ) -> bytes:
        """
        Generates a lip-synced talking-head video from a portrait image and an audio
        track (multipart upload to /v1/videos/sync). Returns the raw mp4 bytes.
        """
        self._ensure_server_ready()

        image_bytes = self._read_media_bytes(image)
        audio_bytes = self._read_media_bytes(audio)

        image_ext = (kwargs.get("image_ext") or "png").lstrip(".")
        audio_ext = (kwargs.get("audio_ext") or "wav").lstrip(".")

        num_inference_steps = int(kwargs.get("num_inference_steps", 30))

        data: Dict[str, Any] = {
            "prompt": prompt or "",
            "fps": self._resolve_fps(kwargs.get("fps")),
            "num_inference_steps": num_inference_steps,
        }
        self._inject_model(data)
        if kwargs.get("negative_prompt"):
            data["negative_prompt"] = kwargs["negative_prompt"]
        seed = kwargs.get("seed")
        if seed is not None and seed != -1:
            data["seed"] = seed

        resolved_duration = self._resolve_duration(
            kwargs.get("duration"), kwargs.get("num_frames"), kwargs.get("fps")
        )

        data["duration"] = resolved_duration

        for scalar_key in ("width", "height", "guidance_scale", "aspect_ratio"):
            if kwargs.get(scalar_key) is not None:
                data[scalar_key] = kwargs[scalar_key]

        extra_params: Dict[str, Any] = {
            "task": "fl2va",
            "duration": resolved_duration,
        }
        extra_params.update(kwargs.get("extra_params", {}))
        data["extra_params"] = json.dumps(extra_params)

        files = [
            ("image", (f"portrait.{image_ext}", io.BytesIO(image_bytes), f"image/{image_ext}")),
            ("audio", (f"voice.{audio_ext}", io.BytesIO(audio_bytes), f"audio/{audio_ext}")),
        ]

        return self._post_sync(
            f"{self.base_url}/v1/videos/sync",
            data,
            files=files,
            timeout=kwargs.get("timeout"),
            label="lipsync",
        )

    def generate_video_first_and_last_frame(
        self,
        prompt: str,
        start_image: Union[bytes, str, Path],
        end_image: Union[bytes, str, Path],
        **kwargs,
    ) -> bytes:
        """
        Public alibi for first/last-frame video generation. Delegates to the existing
        generate_video_first_and_last_frame concrete method (kept for the base API).
        """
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
        """Concrete implementation for FL2V generation (shared by public API)."""
        self._ensure_server_ready()

        start_bytes = self._prepare_image_bytes(start_image)
        end_bytes = self._prepare_image_bytes(end_image)

        data: Dict[str, Any] = {
            "prompt": prompt,
            "fps": self._resolve_fps(kwargs.get("fps")),
            "num_inference_steps": int(kwargs.get("num_inference_steps", 30)),
        }
        self._inject_model(data)
        if kwargs.get("negative_prompt"):
            data["negative_prompt"] = kwargs["negative_prompt"]
        seed = kwargs.get("seed")
        if seed is not None and seed != -1:
            data["seed"] = seed
        resolved_duration = self._resolve_duration(
            kwargs.get("duration"), kwargs.get("num_frames"), kwargs.get("fps")
        )

        data["duration"] = resolved_duration

        for scalar_key in ("width", "height", "guidance_scale"):
            if kwargs.get(scalar_key) is not None:
                data[scalar_key] = kwargs[scalar_key]

        extra_params: Dict[str, Any] = {
            "task": "fl2va",
            "duration": resolved_duration,
            "frame_indices": [0, -1],
        }
        extra_params.update(kwargs.get("extra_params", {}))
        data["extra_params"] = json.dumps(extra_params)

        files = [
            ("input_references", ("start_frame.png", io.BytesIO(start_bytes), "image/png")),
            ("input_references", ("end_frame.png", io.BytesIO(end_bytes), "image/png")),
        ]

        return self._post_sync(
            f"{self.base_url}/v1/videos/sync",
            data,
            files=files,
            timeout=kwargs.get("timeout"),
            label="first/last-frame",
        )

    def health_check(self) -> bool:
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self, **kwargs) -> List[str]:
        try:
            resp = self._session.get(f"{self.base_url}/v1/models", timeout=10)
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return [entry["name"] for entry in _TTV_ZOO]