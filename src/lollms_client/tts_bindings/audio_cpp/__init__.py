
# File: lollms_client/tts_bindings/audio_cpp/__init__.py
"""Text-to-speech binding on top of audio.cpp (``audiocpp_cli``).

audio.cpp is a pure C++ inference engine built on ggml that runs GGUF audio
models locally with zero Python dependencies. This binding drives the prebuilt
``audiocpp_cli`` binary one process per generation, so no VRAM/RAM is held
between calls and the engine can be swapped dynamically on low-end hardware.

Cooperative resource management:
  * every generation runs under a per-host ``FileLock`` so concurrent callers
    serialise GPU access instead of racing for VRAM;
  * the binding participates in the process-wide :class:`ResourceManager`
    contract (priority / footprint / release) like every other local binding;
  * :meth:`unload_model` / :meth:`release_resources` terminate an in-flight
    generation if the coordinator asks for memory.

Install / maintenance is exposed as both commands (see ``description.yaml``)
and a ready-to-use CLI::

    python -m lollms_client.tts_bindings.audio_cpp install-runtime
    python -m lollms_client.tts_bindings.audio_cpp download kokoro_82m
    python -m lollms_client.tts_bindings.audio_cpp check
    python -m lollms_client.tts_bindings.audio_cpp synthesize --text "Hello"
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path

from ascii_colors import ASCIIColors

# Ensure the only Python dependencies the binding needs (downloads / progress).
# pipmaster installs missing packages without assuming build tools are present.
try:
    import pipmaster as pm  # type: ignore

    pm.ensure_packages(["requests"])
except Exception:
    pass

from lollms_client.lollms_tts_binding import LollmsTTSBinding
from lollms_client.lollms_resource_manager import (
    get_resource_manager,
    ResourceFootprint,
    PRIORITY_NORMAL,
)

from . import presets, runtime, hub, server as _server

BindingName = "AudioCppTTSBinding"

try:
    from filelock import FileLock
except ImportError:  # pragma: no cover - optional dependency
    FileLock = None  # type: ignore[assignment]

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


class AudioCppTTSBinding(LollmsTTSBinding):
    """TTS binding that shells out to the native ``audiocpp_cli`` binary."""

    def __init__(self, **kwargs: Any):
        kw = dict(kwargs)
        debug = bool(kw.pop("debug", False))
        kw.pop("binding_name", None)
        super().__init__(binding_name="audio_cpp", debug=debug, **kw)

        cfg = self.config
        sysroot = self.get_system_dir()

        root_override = cfg.get("root_path")
        self.root = (
            self.resolve_system_path(root_override) if root_override else sysroot / "audio_cpp"
        )
        models_override = cfg.get("models_path")
        self.models_path = (
            self.resolve_system_path(models_override)
            if models_override
            else sysroot / "data" / "tts_models" / "audio_cpp"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.models_path.mkdir(parents=True, exist_ok=True)

        self.hf_token = cfg.get("hf_token") or None
        self.auto_install = bool(cfg.get("auto_install", True))
        self.auto_download = bool(cfg.get("auto_download", False))
        self.timeout_s = float(cfg.get("timeout_s", 600))
        self.backend = presets.normalize_backend(cfg.get("backend", "auto"))
        # Device placement: choose which accelerator (or CPU) and which GPU(s).
        # ``device`` is an index (e.g. 0); ``device_name`` is a ggml device name
        # or unique description substring (e.g. "CUDA0"). ``threads`` controls
        # CPU worker threads. All are optional and forwarded to the CLI.
        self.device = cfg.get("device")
        self.device_name = cfg.get("device_name") or None
        self.threads = cfg.get("threads")
        self.language = cfg.get("language") or "en-us"
        self.voice_id = cfg.get("voice_id") or None
        self.model_name = cfg.get("model_name") or None
        # Voice-cloning defaults (set from a cloning profile via the wizard).
        self.reference_audio = cfg.get("reference_audio") or None
        self.reference_text = cfg.get("reference_text") or None
        # Per-profile capability flag: True when the model can clone a voice from
        # a reference WAV (chatterbox, qwen3_tts_base). The wizard persists it from
        # the zoo entry so the cloning app can filter eligible models.
        self.cloning = bool(cfg.get("cloning", False))

        self.profiles = hub.Profiles(self.models_path)
        self._cli_path: Optional[Path] = None
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._active_model: Optional[str] = None

        # Serialise GPU access across processes (mirrors sd.cpp's gpu.lock).
        if FileLock is not None:
            self._gpu_lock = FileLock(
                str(self.root / "audio_cpp.lock"),
                timeout=float(cfg.get("lock_timeout_s", 900)),
            )
        else:  # pragma: no cover - fallback when filelock is missing
            self._gpu_lock = None

        self._zoo: List[Dict[str, Any]] = hub.load_zoo_file()

        # Last-generation info for a HUD: parsed ``--metrics`` values + the
        # model/family/voice/backend/device that produced the last clip.
        self.last_metrics: Dict[str, Any] = {}
        self.last_model_info: Dict[str, Any] = {}

        try:
            get_resource_manager().register("audio_cpp", self)
        except Exception:
            pass

    # ── Logging / progress ───────────────────────────────────────────────────

    def _log(self, message: str) -> None:
        if self.debug:
            ASCIIColors.info(f"[audio_cpp] {message}")

    @staticmethod
    def _emit(progress_callback: Optional[Callable[[dict], None]], payload: Dict[str, Any]) -> None:
        if progress_callback:
            try:
                progress_callback(payload)
            except Exception:
                pass

    # ── Runtime / binary ─────────────────────────────────────────────────────

    def _cli(self) -> Path:
        if self._cli_path is None:
            self._cli_path = runtime.ensure_cli(
                self.root,
                self.config.get("audiocpp_cli_path"),
                self.auto_install,
                self.backend,
                self._log,
            )
        return self._cli_path

    def install_runtime(
        self,
        force: bool = False,
        accelerator: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Downloads a prebuilt ``audiocpp_cli`` for this host (or reuses one)."""
        try:
            accel = presets.normalize_backend(accelerator or self.backend)
            if force or not self.config.get("audiocpp_cli_path"):
                if force:
                    self._cli_path = runtime.install_runtime(
                        self.root, accel, lambda m: self._emit(progress_callback, {"stage": "install-runtime", "message": m})
                    )
                else:
                    self._cli_path = self._cli()
            return {"status": True, "message": f"audiocpp_cli ready: {self._cli_path}", "path": str(self._cli_path)}
        except Exception as exc:
            self._last_error = str(exc)
            return {"status": False, "message": str(exc)}

    def list_devices(self, as_json: bool = False) -> dict:
        """Lists the backend devices audio.cpp can run on.

        Queries ``audiocpp_cli --list-devices`` (with ``--json`` for a
        structured list). Returns ``devices`` (raw text) and ``items`` (parsed
        ``{name, backend, index, memory_mb}`` entries) so a caller can pick a
        backend + device/device-name for placement.
        """
        try:
            cli = self._cli()
            output = runtime.probe_devices(cli)
            items = runtime.list_devices_json(cli)
            return {
                "status": True,
                "message": output.strip() or "(no devices reported)",
                "devices": output,
                "items": items,
            }
        except Exception as exc:
            self._last_error = str(exc)
            return {"status": False, "message": str(exc), "items": []}

    def set_device(self, backend: Optional[str] = None, device: Optional[int] = None,
                   device_name: Optional[str] = None, threads: Optional[int] = None,
                   profile: Optional[Dict[str, Any]] = None) -> dict:
        """Sets the execution placement (backend + device/device-name + threads).

        Works as a binding command (no ``profile`` → updates the binding-wide
        placement) or a *profile command* (``profile`` supplied → the placement
        is returned as the profile's new values so the UI can persist it into
        that profile's ``backend``/``device``/``device_name``/``threads``).

        Example: ``set_device(backend="cuda", device_name="CUDA0")`` pins the
        model to the first CUDA GPU; ``set_device(backend="cpu", threads=8)``
        runs on CPU with 8 worker threads.
        """
        resolved_backend = (
            presets.normalize_backend(backend) if backend is not None else self.backend
        )
        resolved_device = device if device is not None else self.device
        resolved_device_name = device_name if device_name is not None else self.device_name
        resolved_threads = threads if threads is not None else self.threads

        # Binding-wide state only updated when acting at binding scope.
        if profile is None:
            if backend is not None:
                self.backend = resolved_backend
            if device is not None:
                self.device = device
            if device_name is not None:
                self.device_name = device_name
            if threads is not None:
                self.threads = threads
            resolved_backend = self.backend
            resolved_device = self.device
            resolved_device_name = self.device_name
            resolved_threads = self.threads

        message = (
            f"placement: backend={resolved_backend} device={resolved_device} "
            f"device_name={resolved_device_name} threads={resolved_threads}"
        )
        result: Dict[str, Any] = {
            "status": True,
            "message": message,
            "backend": resolved_backend,
            "device": resolved_device,
            "device_name": resolved_device_name,
            "threads": resolved_threads,
        }
        if isinstance(profile, dict):
            alias = profile.get("alias")
            result["profile"] = alias
            result["outputs"] = [
                {"type": "text", "text": message},
                {
                    "type": "action",
                    "action": "set_profile_params",
                    "label": "Apply placement to this profile",
                    "args": {
                        "profile": alias,
                        "params": {
                            "backend": resolved_backend,
                            "device": resolved_device,
                            "device_name": resolved_device_name,
                            "threads": resolved_threads,
                        },
                    },
                },
            ]
        return result

    # ── Model resolution ─────────────────────────────────────────────────────

    def _is_voice_id(self, candidate: Optional[str]) -> bool:
        """True when ``candidate`` matches a known voice preset (not a model)."""
        if not candidate:
            return False
        needle = str(candidate).strip().lower()
        for entry in (self._zoo or hub.load_zoo_file()):
            voices = entry.get("voices") or []
            if any(str(v).strip().lower() == needle for v in voices):
                return True
        for entry in presets.CATALOG:
            if any(str(v).strip().lower() == needle for v in entry.voices):
                return True
        return False

    def _pick_installed_or_default(self) -> tuple[Path, Optional[Dict[str, Any]]]:
        """Returns the first installed GGUF (preferring a zoo-backed one), else
        downloads/uses the default zoo entry."""
        # 1) an already-downloaded zoo model
        for entry in (self._zoo or hub.load_zoo_file()):
            local = self._locate_local(entry)
            if local:
                return local, entry
        # 2) any GGUF lying in the models folder
        if self.models_path.exists():
            hits = sorted(self.models_path.rglob("*.gguf"))
            if hits:
                return hits[0], None
        # 3) default zoo entry (download if allowed)
        zoo = self._zoo or hub.load_zoo_file()
        if zoo:
            entry = zoo[0]
            if self.auto_download:
                res = self._download_entry(entry)
                if res.get("status") and res.get("path"):
                    return Path(res["path"]), entry
            raise FileNotFoundError(
                f"no model is installed; install one first (e.g. '{entry.get('id')}')"
            )
        raise FileNotFoundError("no audio.cpp model is installed")

    def _resolve_model_file(self, model: Optional[str], entry_id: Optional[str] = None) -> tuple[Path, Optional[Dict[str, Any]]]:
        """Resolves ``model`` (profile name, zoo id, filename or path) to a file
        plus the matching zoo/profile metadata, downloading from the zoo when
        ``auto_download`` is enabled.

        If ``model`` is actually a **voice id** (a stale profile where the voice
        was stored as the model name), it falls back to an installed/default
        model and carries the voice over in the returned metadata."""
        meta: Optional[Dict[str, Any]] = None
        model = model or self.model_name

        # A stale profile may carry a voice id in ``model_name`` — resolve it to
        # a real model and remember the voice so ``generate_audio`` can use it.
        if model and self._is_voice_id(model):
            voice_hint = model
            path, entry = self._pick_installed_or_default()
            resolved_meta = dict(entry) if entry else {}
            resolved_meta.setdefault("voice", voice_hint)
            return path, resolved_meta

        if entry_id:
            entry = self._find_zoo(entry_id)
            if not entry:
                raise ValueError(f"unknown zoo model '{entry_id}'")
            meta = entry
            model = entry.get("file") or entry.get("name")

        # 1) explicit path on disk
        if model:
            candidate = Path(model).expanduser()
            if candidate.is_file():
                return candidate, meta
            # 2) already downloaded in models_path (flat or nested)
            direct = self.models_path / candidate.name
            if direct.is_file():
                return direct, meta
            for found in self.models_path.rglob(candidate.name):
                if found.is_file():
                    return found, meta

        # 3) user profile
        profiles = self.profiles.load()
        profile = profiles.get(model or "")
        if profile:
            path = Path(profile["path"])
            if path.is_file():
                meta = meta or dict(profile)
                return path, meta

        # 4) zoo entry by id / name
        matched = self._find_zoo(model or "") if model else None
        if matched:
            meta = matched
            local = self._locate_local(meta)
            if local:
                return local, meta
            if self.auto_download:
                res = self._download_entry(meta)
                if res.get("status") and res.get("path"):
                    return Path(res["path"]), meta
                raise FileNotFoundError(res.get("message", "download failed"))
            raise FileNotFoundError(
                f"model '{matched['id']}' is not downloaded yet (run download_model with model_name='{matched['id']}')"
            )

        raise FileNotFoundError(
            f"could not resolve model '{model}'. Provide a path, a profile name, a zoo id, or run install_model first."
        )

    def _locate_local(self, entry: Dict[str, Any]) -> Optional[Path]:
        file_rel = entry.get("file") or ""
        if not file_rel:
            return None
        basename = Path(file_rel).name
        # exact relative path first
        direct = self.models_path / file_rel
        if direct.is_file():
            return direct
        flat = self.models_path / basename
        if flat.is_file():
            return flat
        for found in self.models_path.rglob(basename):
            if found.is_file():
                return found
        return None

    def _find_zoo(self, model_id: str) -> Optional[Dict[str, Any]]:
        key = (model_id or "").strip().lower()
        if not key:
            return None
        for entry in self._zoo:
            if key in (
                str(entry.get("id", "")).lower(),
                str(entry.get("name", "")).lower(),
                str(entry.get("family", "")).lower(),
            ) or key == Path(str(entry.get("file", ""))).name.lower():
                return entry
        cat_entry = presets.get_entry(model_id)
        if cat_entry:
            return {
                "id": cat_entry.id,
                "name": cat_entry.name,
                "family": cat_entry.family,
                "task": cat_entry.task,
                "repo": cat_entry.repo,
                "file": cat_entry.file,
                "size": f"~{cat_entry.size_mb} MB",
                "type": "gguf",
                "description": cat_entry.description,
                "voices": list(cat_entry.voices),
                "languages": list(cat_entry.languages),
                "license": cat_entry.license,
                "tags": list(cat_entry.tags),
                "link": cat_entry.id,
            }
        return None

    def _family_for(self, meta: Optional[Dict[str, Any]], model_path: Path) -> str:
        if meta and meta.get("family"):
            return str(meta["family"])
        if self.config.get("family"):
            return str(self.config["family"])
        # heuristic: derive from filename
        stem = model_path.name.lower()
        if "kokoro" in stem:
            return "kokoro_tts"
        if "supertonic" in stem:
            return "supertonic"
        if "pocket" in stem:
            return "pocket_tts" if "small" not in stem else "pocket_tts_small"
        if "piper" in stem:
            return "piper_tts"
        if "qwen3" in stem and "tts" in stem:
            return "qwen3_tts"
        if "moss" in stem:
            return "moss_tts_nano"
        if "chatterbox" in stem:
            return "chatterbox"
        raise ValueError(
            f"could not infer audio.cpp '--family' for '{model_path.name}'. Pass family=... via profile or model config."
        )

    # ── Resource contract ────────────────────────────────────────────────────

    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        with self._proc_lock:
            return self._active_proc is not None and self._active_proc.poll() is None

    def has_active_resources(self) -> bool:
        return self.is_model_loaded()

    def get_loaded_models(self) -> List[str]:
        with self._proc_lock:
            if self._active_proc is not None and self._active_proc.poll() is None and self._active_model:
                return [self._active_model]
        return []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        """Terminates an in-flight generation (frees the model process)."""
        with self._proc_lock:
            proc = self._active_proc
            if proc is None or proc.poll() is not None:
                self._active_proc = None
                self._active_model = None
                return True
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            except Exception:
                return False
            finally:
                self._active_proc = None
                self._active_model = None
        return True

    def release_resources(self) -> bool:
        return self.unload_model()

    def resource_priority(self) -> int:
        return PRIORITY_NORMAL

    def resource_footprint(self) -> ResourceFootprint:
        loaded = bool(self.is_model_loaded())
        device = self.backend
        return ResourceFootprint(device=device, estimated_bytes=0, loaded=loaded)

    # ── Shared service (service-sharing doctrine) ────────────────────────────
    # A single ``audiocpp_server`` per role is shared across processes: the
    # binding exposes its stable port and unload endpoint so sibling bindings,
    # the ResourceManager and the demo can attach to an already-running daemon
    # instead of spawning a duplicate.

    def _shared_server(self, model: Optional[str] = None) -> "_server.AudioCppSharedServer":
        """Builds the :class:`AudioCppSharedServer` descriptor for this config."""
        model_path, meta = self._resolve_model_file(model or self.model_name)
        family = self._family_for(meta, model_path)
        try:
            cli = self._cli()
        except Exception:
            cli = None
        exe = _server.find_server_binary(cli, self.root)
        env: Optional[Dict[str, str]] = None
        try:
            lib, data = runtime.ensure_espeak(install=True)
            env = {}
            if lib:
                env["AUDIOCPP_ESPEAK_LIBRARY"] = lib
            if data:
                env["AUDIOCPP_ESPEAK_DATA"] = data
        except Exception:
            env = None
        return _server.AudioCppSharedServer(
            role="tts",
            root=self.root,
            exe=exe,
            model_path=model_path,
            family=family,
            backend=self.backend,
            device=self.device,
            device_name=self.device_name,
            threads=self.threads,
            env=env,
        )

    def get_process_pid(self) -> Optional[int]:
        """OS PID of the shared ``audiocpp_server`` (TTS daemon), else None."""
        try:
            return self._shared_server().pid
        except Exception:
            return None

    def resource_port(self) -> int:
        return self._shared_server().port
    def resource_unload_endpoint(self) -> Optional[str]:
        return "/v1/tasks/unload_all_models"

    def is_server_running(self, model: Optional[str] = None) -> bool:
        """True when a shared ``audiocpp_server`` (TTL role) is already up."""
        try:
            return self._shared_server(model).is_running()
        except Exception:
            return False

    def ensure_server_is_running(self, model: Optional[str] = None,
                                 timeout_s: float = 45.0) -> str:
        """Attaches to a running shared daemon, or starts one (FileLock-guarded).

        Returns ``"attached"`` when an existing daemon was reused, ``"started"``
        when this call spawned it.
        """
        return self._shared_server(model).ensure(timeout_s=timeout_s)

    def start_server(self, model: Optional[str] = None,
                     timeout_s: float = 45.0) -> str:
        """Alias for :meth:`ensure_server_is_running` (starts if needed)."""
        return self.ensure_server_is_running(model=model, timeout_s=timeout_s)

    def shutdown_server(self) -> bool:
        """Stops the shared audio.cpp TTS daemon."""
        try:
            return self._shared_server().shutdown()
        except Exception:
            return False

    def ps(self) -> List[Dict[str, Any]]:
        return [
            {
                "model_name": self._active_model or self.model_name or "on-demand",
                "is_loaded": bool(self.is_model_loaded()),
                "device": f"on-demand ({self.backend})",
                "vram_size": 0,
                "gpu_usage_percent": 0.0,
                "cpu_usage_percent": 0.0,
                "ref_count": 0,
                "status": "running" if self.is_model_loaded() else "idle",
            }
        ]

    # ── Subprocess execution ─────────────────────────────────────────────────

    @staticmethod
    def _parse_metrics(tail: Deque[str]) -> Dict[str, Any]:
        """Parses ``metrics.<key>=<value>`` lines emitted by ``--metrics``."""
        out: Dict[str, Any] = {}
        for line in tail:
            if not line.startswith("metrics."):
                continue
            try:
                key, _, raw = line[len("metrics."):].partition("=")
                key = key.strip()
                raw = raw.strip()
                val: Any
                if key.startswith("memory."):
                    val = raw
                else:
                    try:
                        val = float(raw)
                    except ValueError:
                        val = raw
                out[key] = val
            except Exception:
                continue
        return out

    def _run_cli(
        self,
        args: List[str],
        progress_callback: Optional[Callable[[dict], None]] = None,
        model_label: Optional[str] = None,
    ) -> tuple[int, Deque[str]]:
        """Runs ``audiocpp_cli <args>`` under the GPU lock. Returns (rc, tail)."""
        cli = self._cli()
        cmd = [str(cli), *[str(a) for a in args]]
        if self.debug:
            self._log("exec: " + " ".join(shlex.quote(c) for c in cmd))

        tail: deque[str] = deque(maxlen=60)

        def _execute() -> tuple[int, deque[str]]:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=runtime.run_env(cli),
                cwd=str(cli.parent),
            )
            with self._proc_lock:
                self._active_proc = proc
                self._active_model = model_label
            timer = threading.Timer(self.timeout_s, proc.kill)
            timer.start()
            try:
                if proc.stdout is not None:
                    for line in proc.stdout:
                        line = line.rstrip()
                        if line:
                            tail.append(line)
                            if self.debug:
                                print(line)
                            self._emit(progress_callback, {"stage": "inference", "message": line})
                rc = proc.wait()
            finally:
                timer.cancel()
                with self._proc_lock:
                    self._active_proc = None
                    self._active_model = None
            return rc, tail

        if self._gpu_lock is not None:
            with self._gpu_lock:
                return _execute()
        return _execute()

    # ── Synthesis ────────────────────────────────────────────────────────────

    def _stage_reference_audio(self, reference_audio: Any, workdir: Path) -> str:
        """Returns a filesystem path to the reference clip for voice cloning.

        ``reference_audio`` may be a path (str/Path) or raw bytes — bytes are
        written to a temp ``.wav`` inside ``workdir`` so the CLI can read them.
        Raises ``FileNotFoundError`` when a given path does not exist.
        """
        if isinstance(reference_audio, (bytes, bytearray)):
            dst = workdir / "reference.wav"
            dst.write_bytes(bytes(reference_audio))
            return str(dst)
        p = Path(str(reference_audio)).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"reference audio not found: {p}")
        return str(p)

    def clone_voice(
        self,
        text: str,
        reference_audio: Any,
        reference_text: Optional[str] = None,
        **kwargs: Any,
    ) -> bytes:
        """Convenience wrapper for voice cloning: synthesises ``text`` in the
        voice captured from ``reference_audio`` (path or bytes)."""
        return self.generate_audio(
            text,
            reference_audio=reference_audio,
            reference_text=reference_text,
            task="clon",
            **kwargs,
        )

    def clone_voice_to_file(
        self,
        text: str,
        reference_audio: str,
        reference_text: Optional[str] = None,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Wizard-command wrapper for :meth:`clone_voice` (returns a status dict)."""
        try:
            audio = self.clone_voice(
                text,
                reference_audio,
                reference_text=reference_text,
                model=model_name,
                language=language,
            )
            out = (self.models_path / "clone_output.wav")
            out.write_bytes(audio)
            return {"status": True, "message": f"cloned {len(audio)} bytes to {out}", "path": str(out)}
        except Exception as exc:
            self._last_error = str(exc)
            return {"status": False, "message": str(exc)}

    def generate_audio(
        self,
        text: str,
        voice: Optional[str] = None,
        **kwargs: Any,
    ) -> bytes:
        """Synthesises ``text`` to speech and returns the audio bytes (WAV)."""
        try:
            get_resource_manager().ensure_capacity("audio_cpp")
        except Exception:
            pass

        progress_callback = kwargs.pop("progress_callback", None)
        model_arg = kwargs.pop("model", None)
        entry_id = kwargs.pop("entry_id", None)
        task = kwargs.pop("task", None)
        language = kwargs.pop("language", None) or self.language
        instruct = kwargs.pop("instruct", None)
        family_override = kwargs.pop("family", None)
        extra_args = kwargs.pop("extra_args", None) or self.config.get("extra_args") or []
        extra_args = shlex.split(extra_args) if isinstance(extra_args, str) else list(extra_args)

        model_path, meta = self._resolve_model_file(model_arg, entry_id)
        family = family_override or self._family_for(meta, model_path)

        # ── Voice cloning inputs ────────────────────────────────────────────
        # reference_audio may be a path OR raw audio bytes (written to a temp
        # file); reference_text is the transcript of the reference clip (some
        # families accept/require it). A reference clip implies task=clon.
        raw_ref_audio = (
            kwargs.pop("reference_audio", None)
            or kwargs.pop("ref_audio", None)
            or self.reference_audio
        )
        reference_text = (
            kwargs.pop("reference_text", None)
            or kwargs.pop("ref_text", None)
            or self.reference_text
        )

        task = task or (meta.get("task") if meta else None) or kwargs.pop("mode", None) or "tts"
        is_cloning = bool(raw_ref_audio) or str(task).lower() in ("clon", "clone", "voice_clone", "vc")
        if is_cloning and str(task).lower() in ("tts", ""):
            # A reference clip was supplied on an otherwise-tts model → clone.
            task = "clon"
        voice = voice or (meta.get("voice") if meta else None) or self.voice_id

        # Preferred path: the shared audio.cpp daemon (one persistent process
        # per model, attachable by other lollms-code instances). Only for
        # plain TTS requests — cloning and extra speech knobs keep the CLI.
        _plain_tts = (
            bool(self.config.get("use_shared_server", True))
            and not is_cloning and not raw_ref_audio and not reference_text
            and not instruct
            and kwargs.get("speed") in (None, "")
            and kwargs.get("seed") in (None, "")
            and kwargs.get("duration_seconds") in (None, "")
            and not extra_args
            and str(task).lower() in ("tts", "")
        )
        if _plain_tts:
            try:
                _srv = self._shared_server()
                if _srv.exe is not None:
                    _srv.ensure()
                    _data = _srv.speech(text, voice=voice)
                    if _data:
                        self.last_model_info = {
                            "model": (meta.get("id") if meta else model_path.stem),
                            "family": family, "task": task, "voice": voice,
                            "backend": self.backend, "device": _srv.device,
                            "via": "shared_server",
                        }
                        try:
                            get_resource_manager().mark_used("audio_cpp")
                        except Exception:
                            pass
                        return _data
            except Exception as _shared_exc:
                self._log(f"shared TTS daemon unavailable, using CLI: {_shared_exc}")

        with tempfile.TemporaryDirectory(prefix="audiocpp_") as td:
            td_path = Path(td)
            out_path = td_path / "out.wav"
            args: List[str] = [
                "--task", str(task),
                "--family", str(family),
                "--model", str(model_path),
                "--backend", str(self.backend),
                "--text", str(text),
                "--out", str(out_path),
            ]
            # Device / thread placement (override per call via kwargs).
            device = kwargs.pop("device", self.device)
            device_name = kwargs.pop("device_name", self.device_name)
            threads = kwargs.pop("threads", self.threads)
            if device not in (None, ""):
                args += ["--device", str(device)]
            if device_name:
                args += ["--device-name", str(device_name)]
            if threads not in (None, ""):
                args += ["--threads", str(threads)]
            if language:
                args += ["--language", str(language)]
            if voice:
                args += ["--voice-id", str(voice)]
            if instruct:
                args += ["--instruct", str(instruct)]

            # ── Stage the reference clip for cloning ─────────────────────────
            ref_args: List[str] = []
            if raw_ref_audio not in (None, ""):
                ref_path = self._stage_reference_audio(raw_ref_audio, td_path)
                ref_args += ["--reference-audio", ref_path]
            if reference_text:
                ref_args += ["--reference-text", str(reference_text)]

            # pass through a small set of well-known optional knobs
            for knob, flag in (
                ("speed", "--speed"),
                ("seed", "--seed"),
                ("duration_seconds", "--duration-seconds"),
            ):
                if kwargs.get(knob) not in (None, ""):
                    args += [flag, str(kwargs[knob])]
            args += ref_args
            if "--metrics" not in args and not any(a == "--metrics" for a in extra_args):
                args += ["--metrics"]
            args += [str(a) for a in extra_args]

            rc, tail = self._run_cli(args, progress_callback, model_label=meta.get("id") if meta else model_path.stem)
            if rc != 0 or not out_path.exists():
                raise RuntimeError(
                    f"audiocpp_cli failed (exit {rc}):\n" + "\n".join(tail)
                )
            data = out_path.read_bytes()
            self.last_metrics = self._parse_metrics(tail)
            self.last_model_info = {
                "model": (meta.get("id") if meta else model_path.stem),
                "model_path": str(model_path),
                "family": family,
                "task": task,
                "voice": voice,
                "language": language,
                "backend": self.backend,
                "device": self.device,
                "device_name": self.device_name,
                "threads": self.threads,
                "cloning": bool(raw_ref_audio not in (None, "")),
            }

        try:
            get_resource_manager().mark_used("audio_cpp")
        except Exception:
            pass
        return data

    def text_to_speech(self, text: str, voice: Optional[str] = None, **kwargs: Any) -> bytes:
        """Alias kept for callers that use ``text_to_speech`` naming."""
        return self.generate_audio(text, voice=voice, **kwargs)

    def format_hud(self) -> str:
        """Returns a compact multi-line HUD describing the last generation.

        Shows the model/family/voice/backend/device and the parsed ``--metrics``
        timing (wall time, audio duration, RTF, sample rate). Empty string when
        no generation has happened yet.
        """
        info = self.last_model_info or {}
        m = self.last_metrics or {}
        if not info and not m:
            return ""
        lines: List[str] = []
        if info:
            place = info.get("device_name") or (f"#{info['device']}" if info.get("device") not in (None, "") else "")
            backend = info.get("backend") or ""
            if place:
                backend = f"{backend} ({place})" if backend else str(place)
            lines.append(f"model    : {info.get('model', '?')}  [{info.get('family', '?')}]")
            lines.append(f"task     : {info.get('task', 'tts')}"
                         + (f"  voice: {info.get('voice')}" if info.get("voice") else "")
                         + ("  (cloning)" if info.get("cloning") else ""))
            lines.append(f"backend  : {backend or '?'}")
        dur_ms = m.get("audio_duration_ms")
        wall_ms = m.get("wall_ms")
        if wall_ms is not None:
            lines.append(f"gen time : {float(wall_ms)/1000:.2f}s")
        if dur_ms is not None or wall_ms is not None:
            dur_s = f"{float(dur_ms)/1000:.2f}s" if dur_ms is not None else "?"
            wall_s = f"{float(wall_ms)/1000:.2f}s" if wall_ms is not None else "?"
            lines.append(f"timing   : {dur_s} audio in {wall_s} wall")
        if m.get("rtf") is not None or m.get("x_realtime") is not None:
            rtf = m.get("rtf")
            xrt = m.get("x_realtime")
            parts = []
            if rtf is not None:
                parts.append(f"RTF {float(rtf):.2f}")
            if xrt is not None:
                parts.append(f"{float(xrt):.2f}x realtime")
            lines.append("speed    : " + ", ".join(parts))
        if m.get("sample_rate") is not None:
            lines.append(f"audio    : {int(float(m['sample_rate']))} Hz, "
                         f"{m.get('channels', 1)} ch")
        return "\n".join(lines)

    # ── Introspection ────────────────────────────────────────────────────────

    def list_voices(self, **kwargs: Any) -> List[str]:
        """Returns the voice ids declared for the active/first zoo model."""
        model = kwargs.get("model") or self.model_name
        meta = self._find_zoo(model) if model else None
        if not meta and self._zoo:
            meta = self._zoo[0]
        voices = (meta or {}).get("voices") or []
        if isinstance(voices, list) and voices:
            return [str(v) for v in voices]
        cat_entry = presets.get_entry(model or "")
        if cat_entry and cat_entry.voices:
            return list(cat_entry.voices)
        return []

    def list_models(self, **kwargs: Any) -> List[str]:
        """Lists **installed** TTS models only (downloaded GGUF files + profiles).

        The installable zoo catalogue lives in :meth:`get_zoo` and is fetched
        with the ``download_model`` / ``install_zoo_model`` command — so a
        model picker built from ``list_models()`` shows only what is actually
        on disk. Voices are NOT models — they are exposed via :meth:`list_voices`.
        """
        names: List[str] = []
        if self.models_path.exists():
            for p in sorted(self.models_path.rglob("*.gguf")):
                if p.is_file() and p.name not in names:
                    names.append(p.name)
        for profile in sorted(self.profiles.load().keys()):
            if profile not in names:
                names.append(profile)
        return names

    def list_installed_models(self, **kwargs: Any) -> List[str]:
        """Alias for :meth:`list_models` — clarity for pickers that want installed-only."""
        return self.list_models(**kwargs)

    def list_zoo_models(self, **kwargs: Any) -> List[str]:
        """Lists the installable zoo model ids (not yet necessarily downloaded)."""
        return [str(e.get("id")) for e in (self._zoo or hub.load_zoo_file()) if e.get("id")]

    def list_cloning_models(self, **kwargs: Any) -> List[str]:
        """Lists zoo model ids that support voice cloning (``cloning: true``)."""
        zoo = self._zoo or hub.load_zoo_file()
        return [str(e.get("id")) for e in zoo if e.get("cloning")]

    def supports_cloning(self, model: Optional[str] = None) -> bool:
        """Whether the active model (or ``model``) can clone a voice from a WAV."""
        name = model or self.model_name
        if not name:
            return self.cloning
        entry = self._find_zoo(name)
        if entry is not None:
            return bool(entry.get("cloning", False))
        if name == self.model_name:
            return self.cloning
        cat_entry = presets.get_entry(name)
        return bool(cat_entry and "cloning" in (cat_entry.tags or ()))

    def install_zoo_model(self, model_name: str, **kwargs: Any) -> dict:
        """Installs a model from the curated zoo (alias for ``download_model``)."""
        return self.download_model(model_name, **kwargs)

    # ── Zoo ──────────────────────────────────────────────────────────────────

    def get_zoo(self) -> List[Dict[str, Any]]:
        if not self._zoo:
            self._zoo = hub.load_zoo_file()
        if self._zoo:
            return [
                {
                    "id": entry.get("id", ""),
                    "name": entry.get("name", entry.get("id", "")),
                    "description": entry.get("description", ""),
                    "size": entry.get("size", "unknown"),
                    "type": entry.get("type", "gguf"),
                    "link": entry.get("id") or entry.get("link", ""),
                    "voices": entry.get("voices") or [],
                    "languages": entry.get("languages") or [],
                    "task": entry.get("task", "tts"),
                    "cloning": bool(entry.get("cloning", False)),
                }
                for entry in self._zoo
            ]
        return [presets.entry_to_zoo_dict(e) for e in presets.CATALOG]

    def download_from_zoo(
        self,
        index: Any = None,
        model_name: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Downloads a zoo entry by numeric ``index`` or by ``model_name`` (id/name).

        The wizard's template picker pre-fills ``model_name``; CLI/API callers can
        pass either form.
        """
        zoo_full = self._zoo or hub.load_zoo_file()
        if not zoo_full:
            return {"status": False, "message": "zoos catalogue is empty"}

        # Resolve by explicit model_name first.
        if model_name:
            entry = self._find_zoo(model_name)
            if not entry:
                return {"status": False, "message": f"unknown zoo entry '{model_name}'"}
            return self._download_entry(entry, progress_callback=progress_callback)

        # Resolve by index OR by a numeric/name string in ``index``.
        if isinstance(index, str):
            stripped = index.strip()
            if stripped.lstrip("-").isdigit():
                index = int(stripped)
            else:
                entry = self._find_zoo(stripped)
                if not entry:
                    return {"status": False, "message": f"unknown zoo entry '{stripped}'"}
                return self._download_entry(entry, progress_callback=progress_callback)

        if index is None:
            return {"status": False, "message": "provide a zoo entry index or model_name"}
        try:
            idx = int(index)
        except Exception:
            return {"status": False, "message": f"invalid index '{index}'"}
        if not 0 <= idx < len(zoo_full):
            return {"status": False, "message": f"Index out of bounds (0-{len(zoo_full)-1})"}
        return self._download_entry(zoo_full[idx], progress_callback=progress_callback)

    def _download_entry(
        self,
        entry: Dict[str, Any],
        progress_callback: Optional[Callable[[dict], None]] = None,
        force: bool = False,
    ) -> dict:
        from . import hub as hub_mod

        existing = self._locate_local(entry) if not force else None
        if existing:
            return {"status": True, "message": f"already downloaded: {existing}", "path": str(existing)}

        repo = entry.get("repo") or "audio-cpp/audio.cpp-gguf"
        rel_file = entry.get("file")
        if not rel_file:
            return {"status": False, "message": f"zoo entry '{entry.get('id')}' has no file"}

        try:
            dest = self.models_path / Path(rel_file).parent
            path = hub_mod.download_file(
                repo,
                rel_file,
                dest,
                token=self.hf_token,
                progress=progress_callback or (lambda m: self._emit(progress_callback, {"stage": "download", "message": str(m)})),
            )
            return {"status": True, "message": f"downloaded {path.name}", "path": str(path)}
        except Exception as exc:
            self._last_error = str(exc)
            return {"status": False, "message": f"download failed: {exc}"}

    def download_model(
        self,
        model_name: Any,
        force: bool = False,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs: Any,
    ) -> dict:
        """Downloads a model by zoo id, zoo index, profile name, or HF ``owner/repo``.

        * int / numeric string → zoo entry at that index (tolerates discovery
          callers that pass the list position as the model name)
        * zoo id (e.g. ``kokoro_82m``) → curated file from ``zoo.yaml``
        * ``owner/repo`` (optionally ``::filename``) → arbitrary HF download
        * profile name → re-downloads the profile's recorded file
        """
        # Tolerate an integer / numeric-string zoo index (e.g. install_model(0)).
        if isinstance(model_name, int) and not isinstance(model_name, bool):
            return self.download_from_zoo(index=model_name, progress_callback=progress_callback)
        if isinstance(model_name, str) and model_name.strip().lstrip("-").isdigit():
            return self.download_from_zoo(index=int(model_name.strip()), progress_callback=progress_callback)

        entry = self._find_zoo(model_name)
        if entry:
            return self._download_entry(entry, progress_callback=progress_callback, force=force)

        # arbitrary HF repo
        if "/" in model_name:
            from . import hub as hub_mod

            repo, _, filename = model_name.partition("::")
            filename = filename or kwargs.get("filename")
            try:
                if not filename:
                    files = hub_mod.list_repo_files(repo, self.hf_token)
                    ggufs = [f for f in files if f.endswith(".gguf")]
                    if not ggufs:
                        return {"status": False, "message": f"no .gguf file in {repo}", "candidates": files[:50]}
                    filename = ggufs[0]
                path = hub_mod.download_file(
                    repo,
                    filename,
                    self.models_path / Path(filename).parent,
                    token=self.hf_token,
                    progress=progress_callback,
                )
                return {"status": True, "message": f"downloaded {path.name}", "path": str(path)}
            except Exception as exc:
                self._last_error = str(exc)
                return {"status": False, "message": str(exc)}

        profile = self.profiles.load().get(model_name)
        if profile:
            fake = {"id": model_name, "repo": "audio-cpp/audio.cpp-gguf", "file": Path(profile["path"]).name}
            res = self._download_entry(fake, progress_callback=progress_callback, force=force)
            return res

        return {"status": False, "message": f"unknown model '{model_name}' (not a zoo id, profile, or HF repo)"}

    def install_model(self, model_name: str, **kwargs: Any) -> dict:
        """Base-class alias for :meth:`download_model`."""
        return self.download_model(model_name, **kwargs)

    def pull_model(self, model_name: str, **kwargs: Any) -> dict:
        return self.download_model(model_name, **kwargs)

    def register_model(
        self,
        name: str,
        model_path: str,
        family: str,
        task: str = "tts",
        voice: Optional[str] = None,
        language: Optional[str] = None,
        instruct: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
    ) -> dict:
        """Registers a GGUF file as a reusable profile (cloning fields optional)."""
        try:
            self.profiles.register(
                name, model_path, family, task, voice, language, instruct, extra_args,
                reference_audio=reference_audio, reference_text=reference_text,
            )
            return {"status": True, "message": f"registered profile '{name}'"}
        except Exception as exc:
            self._last_error = str(exc)
            return {"status": False, "message": str(exc)}

    def list_voices_for_profile(self, profile: Optional[Dict[str, Any]] = None) -> List[str]:
        """Profile-aware ``options_from`` hook: the selectable voice ids for a profile.

        Uses the profile's ``model_name`` (falling back to the active/first zoo
        model) so a voice-cloning model returns its curated voices while a
        fixed-voice-free model returns ``[]``.
        """
        model = None
        if isinstance(profile, dict):
            model = profile.get("model_name") or profile.get("model")
        if not model:
            model = self.model_name
        return self.list_voices(model=model) if model else self.list_voices()

    def current_voice(self, profile: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Profile-aware ``default_from`` hook: the profile's currently-selected voice."""
        if isinstance(profile, dict):
            return profile.get("voice_id") or profile.get("voice") or None
        return getattr(self, "voice_id", None) or None

    def set_voice(self, voice: str, profile: Optional[Dict[str, Any]] = None) -> dict:
        """Select the voice id used for synthesis.

        Binding scope (no ``profile``) updates ``self.voice_id``. Profile scope
        (``profile`` supplied) returns a rich ``options`` output reflecting the
        selection so a UI can refresh its dropdown and persist it to the profile.
        """
        if profile is None:
            self.voice_id = voice
            return {"status": True, "message": f"default voice set to '{voice}'"}

        alias = profile.get("alias")
        voices: List[str] = []
        try:
            voices = self.list_voices_for_profile(profile)
        except Exception:
            voices = []
        message = f"Voice '{voice}' selected" + (f" for profile '{alias}'." if alias else ".")
        return {
            "status": True,
            "message": message,
            "voice": voice,
            "profile": alias,
            "outputs": [
                {
                    "type": "options",
                    "name": "voice",
                    "label": "Profile voice",
                    "selected": voice,
                    "options": [{"value": v, "label": v} for v in voices],
                },
                {"type": "text", "text": message},
                {
                    "type": "action",
                    "action": "set_profile_param",
                    "label": f"Set profile voice to '{voice}'",
                    "args": {"profile": alias, "parameter": "voice_id", "value": voice},
                },
            ],
        }

    def clone_voice_for_profile(
        self,
        text: str,
        reference_audio: str,
        reference_text: Optional[str] = None,
        profile: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Profile command: clone a voice from a reference clip for THIS profile.

        Returns a rich ``audio`` output (the synthesised clip) plus an action so a
        UI can persist the reference clip into the profile's ``reference_audio``.
        """
        try:
            ref = Path(reference_audio)
            if not ref.exists():
                return {"status": False, "message": f"reference audio not found: {reference_audio}"}
            model = None
            language = None
            if isinstance(profile, dict):
                model = profile.get("model_name") or profile.get("model")
                language = profile.get("language")
            audio = self.clone_voice(
                text,
                reference_audio,
                reference_text=reference_text,
                model=model,
                language=language,
            )
            out = self.models_path / "clone_output.wav"
            out.write_bytes(audio)
            alias = profile.get("alias") if isinstance(profile, dict) else None
            message = f"cloned {len(audio)} bytes to {out}"
            outputs: List[Dict[str, Any]] = [
                {"type": "text", "text": message},
                {"type": "audio", "path": str(out), "label": "Cloned voice sample"},
            ]
            if isinstance(profile, dict):
                outputs.append({
                    "type": "action",
                    "action": "set_profile_param",
                    "label": "Store reference clip in this profile",
                    "args": {"profile": alias, "parameter": "reference_audio", "value": str(ref)},
                })
            return {"status": True, "message": message, "path": str(out), "outputs": outputs}
        except Exception as exc:  # noqa: BLE001 - commands never raise
            self._last_error = str(exc)
            return {"status": False, "message": str(exc)}

    # ── Setup / diagnostics ──────────────────────────────────────────────────

    def install_espeak(self) -> dict:
        """Provisions eSpeak-ng (needed by Kokoro/Piper) without build tools.

        Installs the pure-wheel ``espeakng-loader`` package through pipmaster and
        reports the resolved library/data paths.
        """
        try:
            lib, data = runtime.ensure_espeak(install=True)
            ok = bool(lib and data)
            result = {
                "status": ok,
                "message": (f"eSpeak-ng ready: {lib}" if ok else
                            "eSpeak-ng unavailable (pipmaster could not install espeakng-loader)"),
                "library": lib,
                "data": data,
            }
            if not ok:
                result["recommendations"] = [
                    "Install the pure-wheel loader: pip install espeakng-loader",
                    "Or install eSpeak-ng with your package manager: sudo apt install -y espeak-ng",
                    "Then re-run install_espeak / restart the binding.",
                ]
            return result
        except Exception as exc:
            self._last_error = str(exc)
            return {
                "status": False,
                "message": str(exc),
                "recommendations": [
                    "Install the pure-wheel loader: pip install espeakng-loader",
                    "Or install eSpeak-ng with your package manager: sudo apt install -y espeak-ng",
                ],
            }

    def check_installation(self) -> Dict[str, Any]:
        """Reports whether the CLI, python deps and at least one model are present."""
        report: Dict[str, Any] = {
            "ready": False,
            "cli": {"ok": False, "path": None},
            "models": {"dir": str(self.models_path), "files": []},
            "python_deps": {},
            "espeak": {"library": None, "data": None},
            "missing": [],
        }
        try:
            cli = self._cli()
            report["cli"] = {"ok": True, "path": str(cli)}
        except Exception as exc:
            detail = str(exc)
            diagnosis = runtime._diagnose_loader_error(detail)
            report["cli"] = {
                "ok": False,
                "path": None,
                "error": detail,
                "diagnosis": diagnosis[0] if diagnosis else None,
                "recommendations": list(diagnosis[1]) if diagnosis else [],
            }
            if diagnosis:
                report["missing"].append(f"audiocpp_cli: {diagnosis[0]}")
            else:
                report["missing"].append(f"audiocpp_cli: {detail}")

        try:
            lib, data = runtime.find_espeak()
            report["espeak"] = {"library": lib, "data": data}
        except Exception:
            pass

        for mod_name in ("requests", "huggingface_hub", "filelock"):
            try:
                __import__(mod_name)
                report["python_deps"][mod_name] = True
            except Exception:
                report["python_deps"][mod_name] = False
                report["missing"].append(f"python module: {mod_name}")

        if self.models_path.exists():
            report["models"]["files"] = [p.name for p in self.models_path.rglob("*.gguf") if p.is_file()]
        if not report["models"]["files"]:
            report["missing"].append("no downloaded model (run download_model)")

        report["ready"] = report["cli"]["ok"] and not report["missing"]
        return report

    def setup(
        self,
        model_name: Optional[str] = None,
        accelerator: Optional[str] = "auto",
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """One-shot: install the CLI runtime, then download a model."""
        steps: Dict[str, Any] = {}
        rt = self.install_runtime(accelerator=accelerator, progress_callback=progress_callback)
        steps["runtime"] = rt
        if not rt.get("status"):
            return {"status": False, "message": rt.get("message"), "steps": steps}

        chosen = model_name or (self._zoo[0]["id"] if self._zoo else "kokoro_82m")
        dl = self.download_model(chosen, progress_callback=progress_callback)
        steps["model"] = dl
        ok = bool(dl.get("status"))
        return {
            "status": ok,
            "message": "Setup complete." if ok else dl.get("message", "model download failed"),
            "steps": steps,
            "ready": self.check_installation(),
        }

    # ── Command discovery (wizard / UI) ──────────────────────────────────────

    def commands(self) -> List[Dict[str, Any]]:
        """Returns UI-ready metadata for every declared command (used by the CLI)."""
        return self.get_command_help() or []

    def __del__(self) -> None:
        try:
            if self._active_proc is not None and self._active_proc.poll() is None:
                self._active_proc.kill()
        except Exception:
            pass
