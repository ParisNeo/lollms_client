
# File: lollms_client/stt_bindings/audio_cpp/__init__.py
"""Speech-to-text binding on top of audio.cpp (``audiocpp_cli``).

audio.cpp is a pure C++ inference engine built on ggml that runs GGUF audio
models locally with zero Python dependencies. This binding drives the prebuilt
``audiocpp_cli`` binary (one process per transcription), so no VRAM/RAM is held
between calls and the engine can be swapped dynamically on low-end hardware.

Pipeline per transcription:
  1. resolve the input audio (path / ``Path`` / raw bytes);
  2. normalise it to 16 kHz mono 16-bit PCM WAV (audio.cpp ASR requires this)
     using ffmpeg when available;
  3. run ``audiocpp_cli --task asr --family <fam> --model <gguf> --audio <wav>``.

Cooperative resource management mirrors the audio.cpp TTS binding: a per-host
``FileLock`` serialises GPU access and the binding participates in the
process-wide :class:`ResourceManager` contract.

Install / maintenance CLI::

    python -m lollms_client.stt_bindings.audio_cpp install-runtime
    python -m lollms_client.stt_bindings.audio_cpp download qwen3_asr
    python -m lollms_client.stt_bindings.audio_cpp check
    python -m lollms_client.stt_bindings.audio_cpp transcribe --audio in.wav
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Union

from ascii_colors import ASCIIColors

from lollms_client.lollms_stt_binding import LollmsSTTBinding, compose_transcript
from lollms_client.lollms_resource_manager import (
    get_resource_manager,
    ResourceFootprint,
    PRIORITY_NORMAL,
)

try:  # pipmaster installs missing Python deps without assuming build tools
    import pipmaster as pm  # type: ignore

    pm.ensure_packages(["requests"])
except Exception:
    pass

try:
    from filelock import FileLock
except Exception:  # pragma: no cover - optional dependency
    FileLock = None  # type: ignore

from lollms_client.tts_bindings.audio_cpp import server as _server
from . import presets, runtime, hub

BindingName = "AudioCppSTTBinding"


class AudioCppSTTBinding(LollmsSTTBinding):
    """Local speech-to-text via audio.cpp (prebuilt ``audiocpp_cli``)."""

    def __init__(self, **kwargs: Any):
        super().__init__(binding_name="audio_cpp", **kwargs)
        self.config: Dict[str, Any] = dict(kwargs)
        self._last_error: Optional[str] = None
        self.debug = bool(kwargs.get("debug", False))
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._active_model: Optional[str] = None

        # Locations (adopt the client-wide lollms data folder resolution).
        sysroot = self.get_system_dir()
        root_override = kwargs.get("root_path")
        self.root = (
            self.resolve_system_path(root_override) if root_override else sysroot / "audio_cpp"
        )
        models_override = kwargs.get("models_path")
        self.models_path = (
            self.resolve_system_path(models_override)
            if models_override
            else sysroot / "data" / "stt_models" / "audio_cpp"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.models_path.mkdir(parents=True, exist_ok=True)

        self.cli_path = kwargs.get("audiocpp_cli_path") or kwargs.get("cli_path")
        self.ffmpeg_exe = kwargs.get("ffmpeg_path") or shutil.which("ffmpeg")

        self.hf_token = kwargs.get("hf_token") or None
        self.auto_install = bool(kwargs.get("auto_install", True))
        self.timeout_s = float(kwargs.get("timeout_s", 600))

        self.backend = presets.normalize_backend(kwargs.get("backend", "auto"))
        self.device = kwargs.get("device")
        self.device_name = kwargs.get("device_name") or None
        self.threads = kwargs.get("threads")
        self.language = kwargs.get("language") or "auto"
        self.model_name = kwargs.get("model_name") or None

        if FileLock is not None:
            self._gpu_lock: Optional[FileLock] = FileLock(
                str(self.root / "audio_cpp.lock"),
                timeout=float(kwargs.get("lock_timeout_s", 900)),
            )
        else:  # pragma: no cover
            self._gpu_lock = None

        self._zoo: List[Dict[str, Any]] = hub.load_zoo_file()
        self.profiles = hub.Profiles(self.models_path)

        # Last-transcription HUD info.
        self.last_metrics: Dict[str, Any] = {}
        self.last_model_info: Dict[str, Any] = {}

        try:
            get_resource_manager().register("audio_cpp_stt", self)
        except Exception:
            pass

    # ── Logging / helpers ────────────────────────────────────────────────────

    def _log(self, message: str) -> None:
        if self.debug:
            ASCIIColors.info(f"[audio_cpp_stt] {message}")

    def _cli(self) -> Path:
        return runtime.ensure_cli(
            self.root,
            self.cli_path,
            self.auto_install,
            self.backend,
            lambda m: self._log(m),
        )

    # ── Model resolution ─────────────────────────────────────────────────────

    def _find_zoo(self, name: Optional[str]) -> Optional[Dict[str, Any]]:
        if not name:
            return None
        key = name.strip().lower()
        for entry in self._zoo:
            if str(entry.get("id", "")).lower() == key or str(entry.get("name", "")).lower() == key:
                return entry
        return None

    def _resolve_model_file(self, model: Optional[str]) -> tuple[Path, Optional[Dict[str, Any]]]:
        """Resolves ``model`` (profile, zoo id, filename or path) to a GGUF file."""
        name = model or self.model_name
        profiles = self.profiles.load()
        if name and name in profiles:
            p = Path(profiles[name]["path"])
            if p.exists():
                meta = self._find_zoo(name) or {"id": name, "family": profiles[name].get("family")}
                return p, meta

        if name:
            p = Path(name).expanduser()
            if p.is_file():
                meta = self._find_zoo(p.stem) or self._find_zoo(name)
                return p, meta

        for p in sorted(self.models_path.rglob("*.gguf")):
            if p.is_file():
                meta = self._find_zoo(p.stem)
                return p, meta

        raise FileNotFoundError(
            "No ASR model found. Run `download_model`/`download_from_zoo` "
            "(e.g. `python -m lollms_client.stt_bindings.audio_cpp download qwen3_asr`)."
        )

    def _family_for(self, meta: Optional[Dict[str, Any]], model_path: Path) -> str:
        if meta and meta.get("family"):
            return str(meta["family"])
        entry = presets.get_entry(model_path.stem)
        if entry:
            return entry.family
        return "qwen3_asr"

    # ── Audio normalisation ──────────────────────────────────────────────────

    def _convert_to_wav(self, input_audio_path: Path, output_wav_path: Path) -> bool:
        """Normalises audio to 16 kHz mono 16-bit PCM WAV via ffmpeg."""
        if not self.ffmpeg_exe:
            return False
        command = [
            self.ffmpeg_exe, "-i", str(input_audio_path),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-y",
            str(output_wav_path),
        ]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=300)
            return proc.returncode == 0
        except Exception:
            return False

    def _stage_audio(self, audio_source: Union[str, Path, bytes], workdir: Path) -> Path:
        """Materialises the input audio to a normalised 16 kHz mono WAV path."""
        if isinstance(audio_source, (bytes, bytearray)):
            raw = workdir / "input_raw.wav"
            raw.write_bytes(bytes(audio_source))
            src = raw
        else:
            src = Path(str(audio_source)).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Audio file not found: {src}")

        # Already a WAV? Still normalise to ensure 16 kHz mono 16-bit PCM.
        out = workdir / "audio16k.wav"
        if self.ffmpeg_exe and self._convert_to_wav(src, out):
            return out
        # No ffmpeg: pass the file straight through (caller must supply 16k mono).
        return src

    # ── Process runner ───────────────────────────────────────────────────────

    def _run_cli(
        self,
        args: List[str],
        progress_callback: Optional[Callable[..., None]] = None,
    ) -> tuple[int, Deque[str]]:
        cli = self._cli()
        cmd = [str(cli), *[str(a) for a in args]]
        self._log("exec: " + " ".join(shlex.quote(c) for c in cmd))

        tail: deque[str] = deque(maxlen=60)

        def _execute() -> tuple[int, deque[str]]:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=runtime.run_env(cli), cwd=str(cli.parent),
            )
            with self._proc_lock:
                self._active_proc = proc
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
            finally:
                timer.cancel()
                with self._proc_lock:
                    self._active_proc = None
            return proc.wait(), tail

        if self._gpu_lock is not None:
            with self._gpu_lock:
                return _execute()
        return _execute()

    # ── Transcription ────────────────────────────────────────────────────────

    def transcribe_audio(
        self,
        audio_source: Union[str, Path, bytes],
        model: Optional[str] = None,
        progress_callback: Optional[Callable[..., None]] = None,
        timestamp: bool = False,
        time_granularity: str = "seconds",
        **kwargs: Any,
    ) -> str:
        """Transcribes ``audio_source`` to text using audio.cpp's ASR task."""
        try:
            get_resource_manager().ensure_capacity("audio_cpp_stt")
        except Exception:
            pass

        model_path, meta = self._resolve_model_file(model)
        family = kwargs.pop("family", None) or self._family_for(meta, model_path)
        language = kwargs.pop("language", None) or self.language or "auto"
        extra_args = kwargs.pop("extra_args", None) or self.config.get("extra_args") or []
        extra_args = shlex.split(extra_args) if isinstance(extra_args, str) else list(extra_args)

        with tempfile.TemporaryDirectory(prefix="audiocpp_stt_") as td:
            td_path = Path(td)
            wav_path = self._stage_audio(audio_source, td_path)

            # Preferred path: the shared audio.cpp daemon (one persistent
            # process per model, attachable by other lollms-code instances).
            if (
                bool(self.config.get("use_shared_server", True))
                and not extra_args and not timestamp
            ):
                try:
                    _srv = self._shared_server()
                    if _srv.exe is not None:
                        _srv.ensure()
                        _text = _srv.transcribe(wav_path)
                        if _text is not None:
                            try:
                                get_resource_manager().mark_used("audio_cpp_stt")
                            except Exception:
                                pass
                            return _text
                except Exception as _shared_exc:
                    if getattr(self, "debug", False):
                        ASCIIColors.info(f"[audio_cpp] shared STT daemon unavailable, using CLI: {_shared_exc}")

            text_out = td_path / "transcript.txt"
            segments_out = td_path / "segments.json"
            words_out = td_path / "words.json"

            args: List[str] = [
                "--task", "asr",
                "--family", str(family),
                "--model", str(model_path),
                "--backend", str(self.backend),
                "--audio", str(wav_path),
                "--text-out", str(text_out),
            ]
            device = kwargs.pop("device", self.device)
            device_name = kwargs.pop("device_name", self.device_name)
            threads = kwargs.pop("threads", self.threads)
            if device not in (None, ""):
                args += ["--device", str(device)]
            if device_name:
                args += ["--device-name", str(device_name)]
            if threads not in (None, ""):
                args += ["--threads", str(threads)]
            if language and language != "auto":
                args += ["--language", str(language)]
            if kwargs.get("diarize") or kwargs.get("word_timestamps"):
                args += ["--segments-out", str(segments_out)]
            args += [str(a) for a in extra_args]

            rc, tail = self._run_cli(args, progress_callback)
            if rc != 0:
                raise RuntimeError(f"audiocpp_cli ASR failed (exit {rc}):\n" + "\n".join(tail))

            raw_text = text_out.read_text(encoding="utf-8", errors="ignore").strip() if text_out.exists() else ""

            # Optional segments for timestamps / diarization.
            segments: List[Dict[str, Any]] = []
            if segments_out.exists():
                try:
                    import json as _json

                    data = _json.loads(segments_out.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        segments = data
                    elif isinstance(data, dict):
                        segments = data.get("segments") or []
                except Exception:
                    segments = []

        if segments:
            return compose_transcript(
                segments,
                timestamp=timestamp,
                granularity=time_granularity,
                diarize=bool(kwargs.get("diarize")),
            )
        if not raw_text:
            return ""
        return compose_transcript(
            [{"start": 0.0, "end": 0.0, "text": raw_text}],
            timestamp=timestamp,
            granularity=time_granularity,
        )

    # ── Resource contract ────────────────────────────────────────────────────

    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return False  # one process per transcription, nothing resident

    def has_active_resources(self) -> bool:
        return False

    def get_loaded_models(self) -> List[str]:
        return []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        return True

    def release_resources(self) -> bool:
        return self.unload_model()

    def resource_priority(self) -> int:
        return PRIORITY_NORMAL

    def resource_footprint(self) -> ResourceFootprint:
        return ResourceFootprint(gpu_mb=0, ram_mb=0)

    # ── Shared service (service-sharing doctrine) ────────────────────────────
    # One ``audiocpp_server`` (ASR role) is shared across processes: expose a
    # stable port + unload endpoint so sibling bindings / the demo attach to an
    # already-running daemon instead of spawning a duplicate.

    def _shared_server(self, model: Optional[str] = None) -> "_server.AudioCppSharedServer":
        model_path, meta = self._resolve_model_file(model or self.model_name)
        family = self._family_for(meta, model_path)
        try:
            cli = self._cli()
        except Exception:
            cli = None
        exe = _server.find_server_binary(cli, self.root)
        return _server.AudioCppSharedServer(
            role="stt",
            root=self.root,
            exe=exe,
            model_path=model_path,
            family=family,
            backend=self.backend,
            device=self.device,
            device_name=self.device_name,
            threads=self.threads,
        )

    def get_process_pid(self) -> Optional[int]:
        """OS PID of the shared ``audiocpp_server`` (STT daemon), else None."""
        try:
            return self._shared_server().pid
        except Exception:
            return None

    def resource_port(self) -> int:
        return self._shared_server().port
    def resource_unload_endpoint(self) -> Optional[str]:
        return "/v1/tasks/unload_all_models"

    def is_server_running(self, model: Optional[str] = None) -> bool:
        """True when a shared ``audiocpp_server`` (ASR role) is already up."""
        try:
            return self._shared_server(model).is_running()
        except Exception:
            return False

    def ensure_server_is_running(self, model: Optional[str] = None,
                                 timeout_s: float = 45.0) -> str:
        """Attaches to a running shared daemon, or starts one (FileLock-guarded)."""
        return self._shared_server(model).ensure(timeout_s=timeout_s)

    def start_server(self, model: Optional[str] = None,
                     timeout_s: float = 45.0) -> str:
        return self.ensure_server_is_running(model=model, timeout_s=timeout_s)

    def shutdown_server(self) -> bool:
        try:
            return self._shared_server().shutdown()
        except Exception:
            return False

    # ── Model listing / zoo / download ───────────────────────────────────────

    def list_models(self, **kwargs: Any) -> List[str]:
        """Lists installed ASR models (downloaded GGUFs + profiles)."""
        names: List[str] = []
        if self.models_path.exists():
            for p in sorted(self.models_path.rglob("*.gguf")):
                if p.is_file() and p.name not in names:
                    names.append(p.name)
        for profile in sorted(self.profiles.load().keys()):
            if profile not in names:
                names.append(profile)
        return names

    def get_zoo(self) -> List[Dict[str, Any]]:
        if not self._zoo:
            self._zoo = hub.load_zoo_file()
        return [
            {
                "id": e.get("id", ""),
                "name": e.get("name", e.get("id", "")),
                "description": e.get("description", ""),
                "size": e.get("size", "unknown"),
                "type": e.get("type", "gguf"),
                "link": e.get("id") or e.get("link", ""),
                "languages": e.get("languages") or [],
                "streaming": bool(e.get("streaming", False)),
                "diarization": bool(e.get("diarization", False)),
            }
            for e in self._zoo
        ]

    def download_model(
        self,
        model_name: Any = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Downloads an ASR model by zoo id, zoo index, or filename."""
        # Tolerate an integer / numeric-string zoo index (e.g. install_model(0)).
        if isinstance(model_name, int) and not isinstance(model_name, bool):
            return self.download_from_zoo(index=model_name, progress_callback=progress_callback)
        if isinstance(model_name, str) and model_name.strip().lstrip("-").isdigit():
            return self.download_from_zoo(index=int(model_name.strip()), progress_callback=progress_callback)

        entry = self._find_zoo(model_name) if model_name else None
        if entry is None:
            if self._zoo:
                entry = self._zoo[0]
            else:
                return {"status": False, "message": "zoo is empty"}
        repo = entry.get("repo")
        file = entry.get("file")
        if not repo or not file:
            return {"status": False, "message": f"zoo entry {entry.get('id')} missing repo/file"}
        try:
            dest = self.models_path / str(entry.get("id", "model"))
            path = hub.download_file(repo, file, dest, token=self.hf_token, progress=progress_callback)
            return {"status": True, "message": f"downloaded {entry.get('id')}", "path": str(path)}
        except Exception as exc:
            return {"status": False, "message": str(exc)}

    def download_from_zoo(
        self,
        index: Optional[int] = None,
        model_name: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Downloads a model from the curated zoo by index or model_name."""
        zoo_full = self._zoo or hub.load_zoo_file()
        if model_name:
            return self.download_model(model_name, progress_callback=progress_callback)
        if index is None:
            return {"status": False, "message": "index or model_name is required"}
        if not (0 <= index < len(zoo_full)):
            return {"status": False, "message": f"index {index} out of range (0..{len(zoo_full) - 1})"}
        return self.download_model(zoo_full[index]["id"], progress_callback=progress_callback)

    def install_model(self, model_name: str, **kwargs: Any) -> dict:
        return self.download_model(model_name, progress_callback=kwargs.get("progress_callback"))

    def install_runtime(
        self,
        accelerator: Optional[str] = "auto",
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        try:
            accel = presets.normalize_backend(accelerator) if accelerator not in (None, "", "auto") else "auto"
            cli = runtime.install_runtime(self.root, accel, lambda m: self._log(m))
            self.cli_path = str(cli)
            return {"status": True, "message": f"audio.cpp CLI ready: {cli}", "path": str(cli)}
        except Exception as exc:
            return {"status": False, "message": str(exc)}

    def check_installation(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "ready": False,
            "cli": {"ok": False, "path": None},
            "models": {"dir": str(self.models_path), "files": []},
            "ffmpeg": bool(self.ffmpeg_exe),
            "missing": [],
        }
        try:
            cli = self._cli()
            report["cli"] = {"ok": True, "path": str(cli)}
        except Exception as exc:
            report["missing"].append(f"audiocpp_cli: {exc}")

        if self.models_path.exists():
            report["models"]["files"] = [p.name for p in self.models_path.rglob("*.gguf") if p.is_file()]
        if not report["models"]["files"]:
            report["missing"].append("no downloaded ASR model (run download_model)")

        report["ready"] = report["cli"]["ok"] and not report["missing"]
        return report

    # ── Profile commands (profile-scoped) ────────────────────────────────────

    #: Static language catalogue offered by the profile ``set_language`` command.
    _PROFILE_LANGUAGES = [
        "auto", "en", "fr", "es", "de", "it", "pt", "nl", "ru", "ar",
        "zh", "ja", "ko", "hi", "tr", "pl",
    ]

    def list_languages_for_profile(self, profile: Optional[Dict[str, Any]] = None) -> List[str]:
        """Profile-aware ``options_from`` hook: the languages this profile may use.

        Receives the full profile so a binding could restrict languages per model;
        audio.cpp ASR accepts the same language set for every model, so this
        returns the static catalogue.
        """
        return list(self._PROFILE_LANGUAGES)

    def set_device(self, backend: Optional[str] = None, device: Optional[int] = None,
                   device_name: Optional[str] = None, threads: Optional[int] = None,
                   profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Set the execution placement for a profile (backend/device/threads).

        Binding scope (no ``profile``) updates the binding-wide placement. Profile
        scope returns the resolved placement plus an ``action`` output so a UI can
        persist it into this profile's ``backend``/``device``/``device_name``/
        ``threads``.
        """
        resolved_backend = (
            presets.normalize_backend(backend) if backend is not None else self.backend
        )
        resolved_device = device if device is not None else self.device
        resolved_device_name = device_name if device_name is not None else self.device_name
        resolved_threads = threads if threads is not None else self.threads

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

    def set_language(self, language: str, profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Set the transcription language for a profile (``auto`` = detect).

        Returns a rich ``options`` output reflecting the selection so a UI can
        refresh its dropdown and persist it into the profile's ``language`` key.
        """
        if profile is None:
            self.language = language
            return {"status": True, "message": f"language set to '{language}'"}

        alias = profile.get("alias")
        options = self.list_languages_for_profile(profile)
        message = f"Language '{language}' selected" + (f" for profile '{alias}'." if alias else ".")
        return {
            "status": True,
            "message": message,
            "language": language,
            "profile": alias,
            "outputs": [
                {
                    "type": "options",
                    "name": "language",
                    "label": "Profile language",
                    "selected": language,
                    "options": [{"value": v, "label": v} for v in options],
                },
                {"type": "text", "text": message},
                {
                    "type": "action",
                    "action": "set_profile_param",
                    "label": f"Set profile language to '{language}'",
                    "args": {"profile": alias, "parameter": "language", "value": language},
                },
            ],
        }


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    b = AudioCppSTTBinding()
    print(b.check_installation())
