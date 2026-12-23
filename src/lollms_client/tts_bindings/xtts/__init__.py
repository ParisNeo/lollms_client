
import os
import sys
import time
import secrets
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any

from filelock import FileLock, Timeout
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from ascii_colors import ASCIIColors

from lollms_client.lollms_tts_binding import LollmsTTSBinding
from lollms_client.lollms_resource_manager import (
    get_resource_manager,
    ResourceFootprint,
    PRIORITY_NORMAL,
)

BindingName = "XTTSClientBinding"


class XTTSClientBinding(LollmsTTSBinding):
    """
    Client binding for the shared, process-safe XTTS v2 server daemon.
    Guarantees a single model footprint in VRAM across all processes and workers.
    """

    def __init__(self, **kwargs):
        if 'model' in kwargs and 'model_name' not in kwargs:
            kwargs['model_name'] = kwargs.pop('model')
        super().__init__(binding_name="xtts", **kwargs)

        global requests, FileLock, Timeout, HTTPAdapter, Retry
        import pipmaster as pm
        pm.ensure_packages(["requests", "filelock", "urllib3"])
        import requests as _requests
        from filelock import FileLock as _FileLock, Timeout as _Timeout
        from requests.adapters import HTTPAdapter as _HTTPAdapter
        from urllib3.util import Retry as _Retry
        requests = _requests
        FileLock = _FileLock
        Timeout = _Timeout
        HTTPAdapter = _HTTPAdapter
        Retry = _Retry

        self.config = kwargs
        self.host = kwargs.get("host", "127.0.0.1")
        self.port = int(kwargs.get("port", 9634))
        self.auto_start_server = kwargs.get("auto_start_server", True)
        self.wait_for_server = kwargs.get("wait_for_server", True)
        self.base_url = f"http://{self.host}:{self.port}"
        self.binding_root = Path(__file__).parent
        self.server_dir = self.binding_root / "server"
        self.venv_dir = self.resolve_system_path(kwargs.get("venv_path", "venv/tts_xtts_venv"))
        self.cache_dir = self.resolve_system_path(kwargs.get("cache_dir", "data/tts_models/xtts"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token_file = self.cache_dir / "xtts_server.token"

        self.service_key = kwargs.get("service_key")
        if not self.service_key and self.token_file.exists():
            try:
                self.service_key = self.token_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass

        self._session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.2, status_forcelist=[502, 503, 504])
        self._session.mount("http://", HTTPAdapter(max_retries=retries))

        self.target_python_version = "3.10"
        self.server_process = None

        if self.auto_start_server:
            self.ensure_server_is_running(self.wait_for_server)

        try:
            get_resource_manager().register("xtts", self)
        except Exception:
            pass

    # ── Resource coordination contract ───────────────────────────────────────
    def resource_priority(self) -> int:
        return PRIORITY_NORMAL

    def resource_port(self) -> Optional[int]:
        return self.port

    def resource_unload_endpoint(self) -> Optional[str]:
        return "/shutdown"

    def resource_footprint(self) -> "ResourceFootprint":
        loaded = False
        try:
            loaded = self.is_server_running()
        except Exception:
            pass
        return ResourceFootprint(device="unknown", estimated_bytes=0, loaded=loaded)

    def release_resources(self) -> bool:
        return self.shutdown_server()

    def _get_headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.service_key:
            headers["Authorization"] = f"Bearer {self.service_key}"
            headers["X-Server-Token"] = self.service_key
        return headers

    def is_server_running(self) -> bool:
        try:
            resp = self._session.get(
                f"{self.base_url}/status",
                headers=self._get_headers(),
                timeout=1.5
            )
            if resp.status_code == 200:
                return resp.json().get("status") == "running"
            elif resp.status_code == 401:
                if self.token_file.exists():
                    try:
                        self.service_key = self.token_file.read_text(encoding="utf-8").strip()
                        retry = self._session.get(f"{self.base_url}/status", headers=self._get_headers(), timeout=1.5)
                        return retry.status_code == 200
                    except Exception:
                        pass
                return True
        except requests.exceptions.RequestException:
            return False
        return False

    def ensure_server_is_running(self, wait: bool = True, timeout_s: int = 120):
        if self.is_server_running():
            return

        lock_path = self.cache_dir / "xtts_server_spawn.lock"
        lock = FileLock(lock_path, timeout=timeout_s)

        try:
            with lock:
                if self.is_server_running():
                    ASCIIColors.green(f"XTTS shared daemon detected on {self.base_url}. Attached successfully.")
                    return
                ASCIIColors.info(f"Spawning shared XTTS server daemon on {self.base_url}...")
                self.start_server(wait=wait, timeout_s=timeout_s)
        except Timeout:
            if self.is_server_running():
                return
            raise RuntimeError(f"Timed out waiting for XTTS shared daemon on {self.base_url}.")

    def install_server_dependencies(self):
        ASCIIColors.info(f"Setting up Python {self.target_python_version} virtual environment in: {self.venv_dir}")
        import pipmaster as pm

        pm_instance = pm.get_pip_manager_for_version(
            self.target_python_version,
            str(self.venv_dir)
        )
        requirements_file = self.server_dir / "requirements.txt"
        success = pm_instance.ensure_requirements(str(requirements_file), verbose=True)
        if not success:
            raise RuntimeError("XTTS server dependency installation failed.")
        self._python_executable = pm_instance.target_python_executable

    def start_server(self, wait: bool = True, timeout_s: int = 120):
        server_script = self.server_dir / "main.py"
        if not self.venv_dir.exists():
            self.install_server_dependencies()
        else:
            if sys.platform == "win32":
                self._python_executable = str(self.venv_dir / "Scripts" / "python.exe")
            else:
                self._python_executable = str(self.venv_dir / "bin" / "python")

        if not self.service_key:
            if self.token_file.exists():
                try:
                    self.service_key = self.token_file.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
            if not self.service_key:
                self.service_key = secrets.token_hex(16)
                try:
                    fd = os.open(str(self.token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        f.write(self.service_key)
                except Exception:
                    self.token_file.write_text(self.service_key, encoding="utf-8")

        voices_dir = self.server_dir / "voices"
        voices_dir.mkdir(parents=True, exist_ok=True)

        command = [
            str(self._python_executable),
            str(server_script),
            "--host", str(self.host),
            "--port", str(self.port),
            "--voices-dir", str(voices_dir),
            "--token", str(self.service_key),
        ]

        log_file_path = self.cache_dir / "xtts_server.log"
        log_f = open(log_file_path, "w", encoding="utf-8")
        try:
            popen_kwargs: Dict[str, Any] = {"stdout": log_f, "stderr": subprocess.STDOUT}
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                popen_kwargs["start_new_session"] = True
            self.server_process = subprocess.Popen(command, **popen_kwargs)
        finally:
            log_f.close()

        if wait:
            start_time = time.time()
            while time.time() - start_time < timeout_s:
                if self.is_server_running():
                    ASCIIColors.green("XTTS server is ready.")
                    return
                time.sleep(1)
            raise TimeoutError(f"XTTS server failed to start within {timeout_s}s.")

    def __del__(self):
        # Do not kill the server on object destruction as it is a shared daemon
        pass

    def shutdown_server(self) -> bool:
        if not self.is_server_running():
            return True
        try:
            resp = self._session.post(f"{self.base_url}/shutdown", headers=self._get_headers(), timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def generate_audio(self, text: str, voice: Optional[str] = None, language: str = "en", **kwargs) -> bytes:
        try:
            get_resource_manager().ensure_capacity("xtts")
        except Exception:
            pass
        self.ensure_server_is_running(True)
        payload = {"text": text, "voice": voice, "language": language}
        payload.update(kwargs)
        response = self._session.post(f"{self.base_url}/generate_audio", json=payload, headers=self._get_headers(), timeout=300)
        response.raise_for_status()
        try:
            get_resource_manager().mark_used("xtts")
        except Exception:
            pass
        return response.content

    def list_voices(self, **kwargs) -> List[str]:
        self.ensure_server_is_running(True)
        response = self._session.get(f"{self.base_url}/list_voices", headers=self._get_headers(), timeout=15)
        response.raise_for_status()
        return response.json().get("voices", [])

    def list_voices_for_profile(self, profile: Optional[Dict[str, Any]] = None) -> List[str]:
        """Profile-aware ``options_from`` hook: the selectable voices for a profile.

        Receives the full profile so a bindings can filter/normalise what it
        offers per model. XTTS exposes the same server voice catalogue for every
        profile, so this simply delegates to :meth:`list_voices`.
        """
        return [v for v in self.list_voices() if isinstance(v, str) and v.strip()]

    def set_voice(self, voice: str, profile: Optional[Dict[str, Any]] = None) -> dict:
        """Profile command: select the voice a profile uses for synthesis.

        Returns a rich ``outputs`` envelope containing the live option list so a
        UI can refresh its voice dropdown after the selection.
        """
        voices: List[str] = []
        try:
            voices = self.list_voices_for_profile(profile)
        except Exception:
            voices = []
        alias = (profile or {}).get("alias") if isinstance(profile, dict) else None
        message = f"Voice '{voice}' selected" + (f" for profile '{alias}'." if alias else ".")
        return {
            "status": True,
            "message": message,
            "voice": voice,
            "outputs": [
                {
                    "type": "options",
                    "name": "voice",
                    "label": "Profile voice",
                    "selected": voice,
                    "options": [{"value": v, "label": v} for v in voices],
                },
                {"type": "text", "text": message},
            ],
        }

    def list_models(self, **kwargs) -> list:
        return ["tts_models/multilingual/multi-dataset/xtts_v2"]

    def upload_voice(self, voice_path: str, voice_name: Optional[str] = None,
                     profile: Optional[Dict[str, Any]] = None) -> dict:
        """Profile command: upload / clone a voice for a profile.

        The reference clip is registered on the XTTS server. When ``profile`` is
        provided and the upload succeeds, the resulting voice name is written
        back into the profile's ``voice`` parameter (when writable) and a rich
        ``audio`` output (the reference clip) is included so a UI can play it
        back for confirmation.
        """
        self.ensure_server_is_running(True)
        voice_file = Path(voice_path)
        if not voice_file.exists():
            return {"status": False, "success": False, "voice_name": None,
                    "message": f"Voice file not found: {voice_path}"}

        with open(voice_file, "rb") as f:
            files = {"voice_file": (voice_file.name, f, f"audio/{voice_file.suffix.lstrip('.')}")}
            data = {"voice_name": voice_name} if voice_name else {}
            response = self._session.post(
                f"{self.base_url}/upload_voice",
                files=files,
                data=data,
                headers=self._get_headers(),
                timeout=60
            )
            response.raise_for_status()
            payload = response.json()

        assigned = payload.get("voice_name") or voice_name or voice_file.stem
        ok = payload.get("success", payload.get("status", True))
        result = dict(payload)
        result.setdefault("status", bool(ok))
        result["voice_name"] = assigned
        result.setdefault("message", f"Voice '{assigned}' uploaded successfully.")

        # Reflect the clone into the profile so the UI can persist it.
        outputs: List[Dict[str, Any]] = [
            {"type": "text", "text": str(result.get("message"))},
            {"type": "audio", "path": str(voice_file), "label": f"Reference clip ({assigned})"},
        ]
        if isinstance(profile, dict):
            outputs.append({
                "type": "action",
                "action": "set_profile_param",
                "label": f"Set profile voice to '{assigned}'",
                "args": {"profile": profile.get("alias"), "parameter": "voice", "value": assigned},
            })
        result["outputs"] = outputs
        return result

    # ── Resource management contract ────────────────────────────────────────
    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return self.is_server_running()

    def has_active_resources(self) -> bool:
        return self.is_server_running()

    def get_loaded_models(self) -> List[str]:
        return ["xtts_v2"] if self.is_server_running() else []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        return self.shutdown_server()

    def install_model(self, model_name: str, **kwargs) -> dict:
        return {"status": True, "message": "XTTS v2 model is downloaded automatically on first use."}

    def get_zoo(self) -> List[Dict[str, Any]]:
        return [{"name": "xtts_v2", "description": "Coqui XTTS v2 multilingual TTS", "size": "~2GB", "type": "pytorch", "link": "tts_models/multilingual/multi-dataset/xtts_v2"}]

    def download_from_zoo(self, index: int, progress_callback: Optional[Any] = None) -> dict:
        return {"status": True, "message": "XTTS v2 model is downloaded automatically on first use."}
