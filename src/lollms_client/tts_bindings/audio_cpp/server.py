
"""Shared ``audiocpp_server`` daemon management (service-sharing doctrine).

audio.cpp ships a long-lived HTTP server (``audiocpp_server``) that loads a model
once and answers many requests. Following the same doctrine as the other
lollms_client bindings (piper_tts, whisper, xtts, …), a binding exposes a
**shared daemon on a stable port** and *attaches* to it if another process
already started one, instead of spawning a private duplicate.

The server serves an OpenAI-compatible surface:

    * TTS: ``POST /v1/audio/speech``           -> WAV bytes
    * STT: ``POST /v1/audio/transcriptions``   -> {"text": ...}
    * ``GET /health``                          -> liveness probe
    * ``POST /v1/tasks/unload_models``         -> free the resident model

This module is shared by the TTS and STT audio.cpp bindings so the spawn /
attach / lock logic lives in ONE place.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

try:  # pragma: no cover - optional dependency present in lollms_client
    from filelock import FileLock, Timeout as _FileLockTimeout
except Exception:  # pragma: no cover
    FileLock = None  # type: ignore
    _FileLockTimeout = Exception  # type: ignore

_HEALTH_TIMEOUT_S = 1.5
_START_TIMEOUT_S = 45.0
_POLL_S = 0.4


# ── Port allocation ─────────────────────────────────────────────────────────

def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _stable_port(key: str, lo: int = 18100, hi: int = 18999) -> int:
    """Deterministically maps ``key`` to a port in ``[lo, hi]``.

    A stable port lets *another* process find the already-running daemon by
    probing the same address, which is the whole point of service sharing.
    """
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return lo + (int.from_bytes(digest[:2], "big") % (hi - lo + 1))


def _read_port_file(path: Path) -> Optional[int]:
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["port"])
    except Exception:
        return None


def _write_port_file(path: Path, port: int) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"port": port}), encoding="utf-8")
    except Exception:
        pass


# ── HTTP probes ─────────────────────────────────────────────────────────────

def _get(url: str, timeout: float = _HEALTH_TIMEOUT_S) -> Optional[bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ── Server locator ──────────────────────────────────────────────────────────

def find_server_binary(cli_path: Optional[Path], root: Path) -> Optional[Path]:
    """Locates ``audiocpp_server`` next to the CLI (or anywhere under ``root``)."""
    if cli_path is not None:
        cand = Path(cli_path).with_name(
            "audiocpp_server.exe" if os.name == "nt" else "audiocpp_server"
        )
        if cand.is_file():
            return cand
    try:
        for cand in Path(root).rglob("audiocpp_server*"):
            if cand.is_file():
                return cand
    except Exception:
        pass
    return None


# ── The shared daemon ───────────────────────────────────────────────────────

class AudioCppSharedServer:
    """Owns (or attaches to) the shared ``audiocpp_server`` for one role.

    ``role`` is ``"tts"`` or ``"stt"``. The instance is *lazy*: it only touches
    the network when :meth:`is_running` / :meth:`ensure` is called.
    """

    def __init__(
        self,
        *,
        role: str,
        root: Path,
        exe: Optional[Path],
        model_path: Optional[Path],
        family: str,
        backend: str = "cpu",
        device: Optional[str] = None,
        device_name: Optional[str] = None,
        threads: Optional[int] = None,
        env: Optional[Dict[str, str]] = None,
        port: Optional[int] = None,
    ) -> None:
        self.role = role
        self.root = Path(root)
        self.exe = Path(exe) if exe else None
        self.model_path = Path(model_path) if model_path else None
        self.family = family
        self.backend = backend or "cpu"
        self.device = device
        self.device_name = device_name
        self.threads = threads
        self.task = "tts" if role == "tts" else "asr"
        self._env = dict(env) if env else None
        self._proc: Optional[subprocess.Popen] = None

        # Stable port keyed by role + root + model so every process agrees on
        # the same daemon address for the same configuration.
        self._port_file = self.root / f"audiocpp_{role}_server.port"
        self._pid_file = self.root / f"audiocpp_{role}_server.pid"
        self._lock_path = self.root / f"audiocpp_{role}_server_spawn.lock"
        base_port = port or _read_port_file(self._port_file) or _stable_port(
            f"{role}:{self.root}:{self.model_path or family}"
        )
        self.port = int(base_port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def pid(self) -> Optional[int]:
        """Process id of the daemon backing this role, or None when unknown.

        When *we* spawned it, ``_proc.pid`` is authoritative. When we merely
        attached to a shared daemon (another process spawned it), fall back to
        the pid file written by the spawner, validated for liveness via psutil.
        """
        if self._proc is not None and self._proc.pid:
            return int(self._proc.pid)
        try:
            raw = self._pid_file.read_text(encoding="utf-8").strip()
            pid = int(raw)
        except Exception:
            return None
        try:
            import psutil  # type: ignore

            if psutil.pid_exists(pid):
                return pid
        except Exception:
            # psutil unavailable — trust the pid file as-is.
            return pid if pid > 0 else None
        return None

    # ── Liveness ────────────────────────────────────────────────────────────
    def is_running(self) -> bool:
        """True when a healthy ``audiocpp_server`` answers on :attr:`port`."""
        raw = _get(f"{self.base_url}/health")
        if not raw:
            return False
        try:
            return json.loads(raw.decode("utf-8", "replace")).get("status") == "ok"
        except Exception:
            return True  # reachable HTTP 200 with unexpected body still means alive

    # ── Spawn / attach ──────────────────────────────────────────────────────
    def _args(self) -> list[str]:
        if self.exe is None:
            raise RuntimeError("audiocpp_server executable not found (install the runtime).")
        if self.model_path is None:
            raise RuntimeError("No audio.cpp model resolved to run the shared server.")
        args = [
            str(self.exe),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--model", str(self.model_path),
            "--family", self.family,
            "--task", self.task,
            "--backend", self.backend,
            "--no-ui",
        ]
        if self.device is not None:
            args += ["--device", str(self.device)]
        if self.device_name:
            args += ["--device-name", str(self.device_name)]
        if self.threads:
            args += ["--threads", str(self.threads)]
        return args

    def _spawn(self) -> None:
        env = dict(os.environ)
        if self._env:
            env.update({k: str(v) for k, v in self._env.items() if v})
        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:  # detach on POSIX so the daemon outlives the caller
            popen_kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(self._args(), **popen_kwargs)
        _write_port_file(self._port_file, self.port)
        try:
            self._pid_file.write_text(str(self._proc.pid), encoding="utf-8")
        except Exception:
            pass

    def _wait_healthy(self, timeout_s: float = _START_TIMEOUT_S) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.is_running():
                return True
            if self._proc is not None and self._proc.poll() is not None:
                return self.is_running()  # exited but maybe another one is up
            time.sleep(_POLL_S)
        return False

    def ensure(self, timeout_s: float = _START_TIMEOUT_S) -> str:
        """Attaches to a running daemon, or starts one under a FileLock.

        Returns ``"attached"`` when an existing daemon was reused, or
        ``"started"`` when this call spawned a new one.
        """
        if self.is_running():
            _write_port_file(self._port_file, self.port)
            return "attached"

        def _launch() -> str:
            if self.is_running():
                return "attached"
            # If our stable port is busy by something else, fall back to a free
            # one and remember it so siblings attach to the same address.
            if not _port_is_free(self.port) and not self.is_running():
                self.port = _next_free_port(self.port)
                _write_port_file(self._port_file, self.port)
            self._spawn()
            if self._wait_healthy(timeout_s):
                return "started"
            self._terminate_proc()

            # GPU couldn't start (out of memory / busy): retry once on CPU so
            # the modality still comes up instead of failing the session.
            dev = (str(self.device) if self.device is not None else "").strip().lower()
            if dev and dev not in ("cpu", "none"):
                print(f"[audio_cpp:{self.role}] GPU start failed — retrying on CPU.")
                self.device = "cpu"
                self.device_name = None
                if not _port_is_free(self.port) and not self.is_running():
                    self.port = _next_free_port(self.port)
                    _write_port_file(self._port_file, self.port)
                self._spawn()
                if self._wait_healthy(timeout_s):
                    return "started"
                self._terminate_proc()

            raise RuntimeError(
                f"audiocpp_server ({self.role}) did not become healthy on "
                f"{self.base_url} within {timeout_s:.0f}s."
            )

        if FileLock is None:
            return _launch()
        try:
            lock = FileLock(str(self._lock_path), timeout=timeout_s + 10)
            with lock:
                return _launch()
        except _FileLockTimeout:
            if self.is_running():
                return "attached"
            raise RuntimeError(
                f"Timed out waiting for the shared audiocpp_server ({self.role}) "
                f"spawn lock on {self.base_url}."
            )

    # ── Teardown ────────────────────────────────────────────────────────────
    def _terminate_proc(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def shutdown(self) -> bool:
        """Unloads the model; kills the daemon only if *we* spawned it.

        A shared daemon (one we merely attached to) is intentionally kept alive
        for other processes / the next run — we only free its resident model.
        Returns ``True`` when the unload succeeded and either the daemon we own
        stopped or the shared daemon acknowledged the unload.
        """
        unloaded_ok = False
        try:
            _post_json(f"{self.base_url}/v1/tasks/unload_all_models", {}, timeout=5.0)
            unloaded_ok = True
        except Exception:
            pass
        owned = self._proc is not None
        self._terminate_proc()
        # If we owned the process it should be gone now; if shared, it stays up
        # (that is the point of sharing) but the model was released.
        return unloaded_ok or (owned and not self.is_running())

    # ── Requests (OpenAI-compatible) ────────────────────────────────────────
    def speech(self, text: str, voice: Optional[str] = None,
               timeout: float = 180.0) -> bytes:
        payload: Dict[str, Any] = {"model": self.family, "input": text}
        if voice:
            payload["voice"] = voice
        return _post_json(f"{self.base_url}/v1/audio/speech", payload, timeout)

    def transcribe(self, wav_path: Path, timeout: float = 180.0) -> str:
        payload = {"model": self.family, "audio": str(Path(wav_path).resolve())}
        raw = _post_json(f"{self.base_url}/v1/audio/transcriptions", payload, timeout)
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
            text = data.get("text", "")
        except Exception:
            text = raw.decode("utf-8", "replace")
        return text if isinstance(text, str) else str(text)


def _next_free_port(start: int, span: int = 200) -> int:
    for p in range(start + 1, start + span):
        if _port_is_free(p):
            return p
    # Last resort: OS-assigned ephemeral port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
