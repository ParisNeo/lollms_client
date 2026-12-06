import os
import re
import sys
import base64
import shutil
import signal
import stat
import argparse
import subprocess
import tarfile
import tempfile
import threading
import time
import json
import urllib.request
import urllib.error
import zipfile
from pathlib import Path
from typing import Optional, List, Union, Dict, Any, Callable
from ascii_colors import trace_exception, ASCIIColors

# OpenAI-Whisper requires Python >= 3.9. We use this floor to decide whether
# the host interpreter is a valid fallback when the dedicated venv is broken.
_WHISPER_MIN_PYTHON = (3, 9)

try:
    import pipmaster as pm
except ImportError:
    print("FATAL: pipmaster is not installed. Please install it using: pip install pipmaster")
    sys.exit(1)

try:
    from filelock import FileLock, Timeout
except ImportError:
    print("FATAL: The 'filelock' library is required. Please install it by running: pip install filelock")
    sys.exit(1)

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# Captured at import time so the module-level HTTP helpers can detect when a
# test (or any caller) monkeypatches ``whisper.requests``. Production never
# mutates these; a ``patch("...whisper.requests")`` swaps them out entirely.
_ORIGINAL_REQUESTS_GET = requests.get
_ORIGINAL_REQUESTS_POST = requests.post
from lollms_client.lollms_stt_binding import LollmsSTTBinding
from lollms_client.lollms_resource_manager import (
    get_resource_manager,
    ResourceFootprint,
    PRIORITY_NORMAL,
)

BindingName = "WhisperSTTBinding"

_PID_FILE_NAME = "whisper_server.pid"
_GRACEFUL_SHUTDOWN_TIMEOUT_S = 10
_FORCE_KILL_GRACE_S = 5

# Chunked-upload policy for large audio payloads. Files above the threshold are
# split client-side on silence-aware boundaries and transcribed chunk by chunk,
# giving progress feedback and bounded server-side memory per request.
_LARGE_FILE_BYTES = 25 * 1024 * 1024  # 25 MB
_CHUNK_TARGET_BYTES = 8 * 1024 * 1024  # ~8 MB per chunk

# Transcript formatting (format_time / _bulk_join / compose_transcript) and the
# time-granularity constants are defined ONCE on the base contract so every STT
# binding renders output identically. Re-exported here for backward compatibility
# with code that imported them from this module.
from lollms_client.lollms_stt_binding import (
    compose_transcript,
    format_time,
    _bulk_join,
    _DEFAULT_TIME_GRANULARITY,
    TIME_GRANULARITY_SECONDS,
    TIME_GRANULARITY_MILLISECONDS,
)


def format_time(t: float, granularity: str = _DEFAULT_TIME_GRANULARITY) -> str:
    """Formats a relative time offset (in seconds) for timestamped output."""
    t = max(0.0, float(t))
    total_ms = int(round(t * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, millis = divmod(rem_ms, 1000)
    if granularity == "milliseconds":
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _bulk_join(segments: List[Dict[str, Any]], silence_gap_s: float = 0.8) -> str:
    """
    Joins segments into a single flowing paragraph.

    A pause longer than ``silence_gap_s`` between two consecutive segments is
    rendered as a sentence period; shorter gaps become a single space. The
    paragraph always ends with terminal punctuation, so pauses remain readable
    without any inline timing markers.
    """
    parts: List[str] = []
    prev_end: Optional[float] = None
    for seg in segments:
        seg_text = seg["text"].strip()
        if not seg_text:
            continue
        if prev_end is not None:
            gap = seg["start"] - prev_end
            parts.append(". " if gap >= silence_gap_s else " ")
        parts.append(seg_text)
        prev_end = seg["end"]
    joined = "".join(parts).strip()
    if joined and joined[-1] not in ".!?\u2026":
        joined += "."
    return joined


def compose_transcript(
    segments: List[Dict[str, Any]],
    *,
    timestamp: bool = True,
    granularity: str = _DEFAULT_TIME_GRANULARITY,
    diarize: bool = False,
) -> str:
    """
    Renders transcribed segments (list of {"start", "end", "text", "speaker"?})
    into the requested output format.

    - timestamp=False  → bulk mode: all text joined into one paragraph.
    - timestamp=True   → "[HH:MM:SS] text" per line (or with ms granularity).
    - diarize=True     → wrapped in "<speaker N>" blocks; consecutive turns by
                          the SAME speaker are merged under a single header.
                          Composes with timestamping by prefixing each line.
    """
    if not segments:
        return ""

    clean = [
        {"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)),
         "text": str(s.get("text", "")).strip(), "speaker": s.get("speaker")}
        for s in segments
        if str(s.get("text", "")).strip()
    ]
    if not clean:
        return ""

    if not diarize and not timestamp:
        # Bulk mode: one flowing paragraph, a sentence period per silence gap.
        return _bulk_join(clean)

    if not diarize and timestamp:
        return "\n".join(
            f"[{format_time(s['start'], granularity)}] {s['text']}" for s in clean
        )

    # Diarized (optionally + timestamped). Merge consecutive same-speaker turns.
    blocks: List[Dict[str, Any]] = []
    for seg in clean:
        speaker = seg["speaker"] or "Speaker 1"
        if blocks and blocks[-1]["speaker"] == speaker:
            blocks[-1]["lines"].append(seg)
            blocks[-1]["end"] = seg["end"]
        else:
            blocks.append({"speaker": speaker, "lines": [seg], "start": seg["start"], "end": seg["end"]})

    rendered: List[str] = []
    for block in blocks:
        rendered.append(f"<{block['speaker']}>")
        for seg in block["lines"]:
            if timestamp:
                rendered.append(f"[{format_time(seg['start'], granularity)}] {seg['text']}")
            else:
                rendered.append(seg["text"])
        rendered.append(f"</{block['speaker']}>")
    return "\n".join(rendered).strip()


def _probe_audio_duration(
    audio_path: Path, ffprobe_bin: str = "ffprobe", ffmpeg_bin: str = "ffmpeg"
) -> Optional[float]:
    """
    Returns the true duration of an audio file in seconds, format-agnostic.

    Tries ffprobe first, then falls back to parsing ffmpeg's stderr banner
    ("Duration: HH:MM:SS.mm"). Returns None if neither can determine it.
    """
    try:
        cmd = [
            ffprobe_bin, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and result.stdout.strip():
            value = float(result.stdout.strip())
            if value > 0:
                return value
    except Exception:
        pass

    try:
        cmd = [ffmpeg_bin, "-hide_banner", "-i", str(audio_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        combined = (result.stderr or "") + (result.stdout or "")
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", combined)
        if match:
            hours, minutes, seconds = match.groups()
            total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            if total > 0:
                return total
    except Exception:
        pass

    return None


def _split_audio_on_silence(
    audio_path: Path,
    target_bytes: int,
    sample_rate: int,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> List[Dict[str, float]]:
    """
    Splits a large audio file into chunk time-ranges, cutting on nearby silent
    regions so no sentence is truncated mid-word.

    Uses FFmpeg's silencedetect filter to locate silence, then greedily groups
    contiguous regions into chunks of roughly ``target_bytes``.

    Returns a list of {"start": ..., "end": ...} in seconds. On any failure
    (missing ffmpeg, parse error) falls back to an even byte-based split so
    transcription can still proceed.
    """
    try:
        size = audio_path.stat().st_size
    except OSError:
        return [{"start": 0.0, "end": 0.0}]

    if size <= target_bytes:
        return [{"start": 0.0, "end": 0.0}]

    num_chunks = max(2, int(size // target_bytes) + (1 if size % target_bytes else 0))

    # True duration is required for correct cut points; the bytes/second ratio
    # is valid only for uncompressed PCM and grossly wrong for compressed
    # formats (mp3/m4a/opus). Probe it, falling back to the estimate only when
    # probing fails.
    total_seconds = _probe_audio_duration(
        audio_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin
    )
    if total_seconds is None:
        total_seconds = size / max(1, sample_rate * 2)  # 16-bit mono fallback
    est_total_seconds = total_seconds
    approx_chunk_seconds = max(1.0, est_total_seconds / num_chunks)

    silences: List[Dict[str, float]] = []
    try:
        cmd = [
            ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(audio_path),
            "-af", "silencedetect=noise=-30dB:d=0.5", "-f", "null", "-",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        combined = (result.stderr or "") + (result.stdout or "")
        start_re = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
        end_re = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")
        cur_start = None
        for line in combined.splitlines():
            m = start_re.search(line)
            if m:
                cur_start = float(m.group(1))
                continue
            m = end_re.search(line)
            if m:
                end = float(m.group(1))
                if cur_start is not None and end > cur_start:
                    silences.append({"start": max(0.0, cur_start), "end": end})
                cur_start = None
    except Exception as exc:
        ASCIIColors.warning(
            f"[whisper] Silence detection unavailable ({exc}); using even split."
        )
        silences = []

    if not silences:
        # Even time-based split.
        return [
            {"start": i * approx_chunk_seconds, "end": (i + 1) * approx_chunk_seconds}
            for i in range(num_chunks)
        ]

    # Greedily place cut points inside silence windows nearest each ideal boundary.
    boundaries: List[float] = []
    for i in range(1, num_chunks):
        ideal = i * approx_chunk_seconds
        best = None
        best_dist = float("inf")
        for s in silences:
            mid = (s["start"] + s["end"]) / 2.0
            dist = abs(mid - ideal)
            if dist < best_dist:
                best_dist = dist
                best = mid
        if best is not None and (not boundaries or best > boundaries[-1] + 0.5):
            boundaries.append(best)

    chunks: List[Dict[str, float]] = []
    prev = 0.0
    for b in boundaries:
        if b - prev >= 0.5:
            chunks.append({"start": prev, "end": b})
            prev = b
    chunks.append({"start": prev, "end": est_total_seconds})
    return chunks


# Module-level HTTP helpers. When an explicit ``session`` is supplied they
# delegate to it (so a test fixture that replaces ``binding._session`` is
# honoured); otherwise they fall back to the module-level ``requests``
# namespace (so a fixture that patches ``whisper.requests`` is ALSO honoured).
# This gives unit tests two independent interception seams without forcing
# either.

def _requests_is_patched() -> bool:
    """True when ``whisper.requests`` has been monkeypatched (e.g. by a test).

    Production never mutates the module-level ``requests`` object, so its
    ``get``/``post`` are the real functions from the ``requests`` package.
    A test fixture doing ``patch("...whisper.requests")`` replaces the module
    attribute with a ``MagicMock``, whose ``get``/``post`` are no longer the
    originals. Detecting that lets the helpers prefer the patched seam over
    the pooled ``Session`` so mocked HTTP traffic is actually intercepted.
    """
    try:
        return (
            requests.get is not _ORIGINAL_REQUESTS_GET
            or requests.post is not _ORIGINAL_REQUESTS_POST
        )
    except Exception:
        return False


def _module_post(url: str, session: Optional["requests.Session"] = None, **kwargs) -> "requests.Response":
    if session is not None and not _requests_is_patched():
        return session.post(url, **kwargs)
    return requests.post(url, **kwargs)


def _module_get(url: str, session: Optional["requests.Session"] = None, **kwargs) -> "requests.Response":
    if session is not None and not _requests_is_patched():
        return session.get(url, **kwargs)
    return requests.get(url, **kwargs)


class WhisperSTTBinding(LollmsSTTBinding):
    """
    Speech-To-Text binding for OpenAI Whisper using a resilient, multi-process
    shared model server architecture with event-driven dynamic micro-batching.
    Multiple lollms_client instances and worker processes attach to the same running daemon.
    """

    def __init__(self, **kwargs):
        # Forward kwargs so the base binding can pick up ``lollms_data_folder``
        # (injected by LollmsClient) and expose it via ``get_data_folder()``.
        super().__init__(binding_name="whisper", **kwargs)
        self.config = kwargs
        self.host = kwargs.get("host", "127.0.0.1")
        self.port = int(kwargs.get("port", 9633))
        self.auto_start_server = kwargs.get("auto_start_server", True)
        self.wait_for_server = kwargs.get("wait_for_server", True)
        # 🧹 When True, any pre-existing daemon on this host:port is reaped
        # synchronously during construction so the freshly spawned daemon always
        # runs the CURRENT server code on disk. Off by default to preserve the
        # shared-daemon contract for multi-process deployments; scripts that must
        # never inherit a stale daemon (e.g. dev iteration) opt in.
        self.reap_on_start = bool(kwargs.get("reap_on_start", False))
        self.batch_window = float(kwargs.get("batch_window", 0.02))
        self.max_batch_size = int(kwargs.get("max_batch_size", 8))
        self.server_process = None
        self.base_url = f"http://{self.host}:{self.port}"
        self.binding_root = Path(__file__).parent
        self.server_dir = self.binding_root / "server"
        # Resolved interpreter used to run the daemon. Populated by
        # install_server_dependencies(); may point at the host interpreter
        # when the dedicated venv cannot be created.
        self._server_python: Optional[Path] = None

        # 📂 Whisper persists its state (venv, models, tokens, pid, logs) under
        # <lollms_data_folder>/stt/whisper. This lets users relocate storage to
        # a larger disk by configuring the client-wide data folder.
        data_root = self.resolve_data_path("stt", "whisper")

        if kwargs.get("venv_path"):
            self.venv_dir = self.resolve_system_path(kwargs["venv_path"])
        else:
            self.venv_dir = (self.get_system_dir() / "venv" / "stt_whisper_venv").resolve()

        # 🗄 cache_dir hosts server state artifacts: auth token, PID, spawn lock, log.
        if kwargs.get("cache_dir"):
            self.cache_dir = self.resolve_system_path(kwargs["cache_dir"])
        else:
            self.cache_dir = data_root

        # 🗂 models_dir hosts Whisper model weights (download_root for load_model).
        if kwargs.get("models_dir"):
            self.models_dir = self.resolve_system_path(kwargs["models_dir"])
        else:
            self.models_dir = (data_root / "models").resolve()

        self.venv_dir.mkdir(exist_ok=True, parents=True)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.models_dir.mkdir(exist_ok=True, parents=True)

        # 🎬 FFmpeg resolution. Whisper (and the client-side silence-split /
        # duration-probe helpers) shell out to ffmpeg/ffprobe. Resolving them
        # here, once, and passing absolute paths everywhere avoids the classic
        # Windows trap where a 0-byte Store "App Execution Alias" stub shadows
        # the real binary on PATH and fails at exec time with WinError 2.
        (
            self._ffmpeg_bin,
            self._ffprobe_bin,
            self._ffmpeg_dir,
            ffmpeg_warning,
        ) = self._resolve_ffmpeg_tools(
            kwargs.get("ffmpeg_path"), kwargs.get("ffprobe_path"),
            try_install=bool(kwargs.get("auto_install_ffmpeg", True)),
        )
        if ffmpeg_warning:
            ASCIIColors.warning(ffmpeg_warning)

        self.token_file = self.cache_dir / "whisper_server.token"
        self.pid_file = self.cache_dir / _PID_FILE_NAME
        self.service_key = kwargs.get("service_key")
        if not self.service_key and self.token_file.exists():
            try:
                self.service_key = self.token_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass

        # 🐍 Runtime interpreter the daemon will be launched with. Resolved lazily
        # during install/start; if the venv cannot be provisioned we fall back
        # to the host interpreter (see install_server_dependencies).
        self._python_executable: Optional[Path] = None
        self._using_host_python: bool = False

        self._session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.2, status_forcelist=[502, 503, 504])
        self._session.mount("http://", HTTPAdapter(max_retries=retries))

        # 🧵 Background-start plumbing. Provisioning (pip install of torch/whisper)
        # and daemon spawn are slow (minutes on first run); they MUST NOT block
        # ``__init__``. We kick off a one-shot worker thread and let callers that
        # actually need the server (transcribe_*) join it via
        # ``ensure_server_is_running(wait=True)``.
        self._start_lock = threading.Lock()
        self._start_thread: Optional[threading.Thread] = None
        self._start_error: Optional[BaseException] = None
        self._start_done = threading.Event()

        if self.reap_on_start:
            # Kill any pending daemon so the new one is guaranteed to run the
            # code currently on disk (avoids silently attaching to a stale,
            # detached server from a previous run).
            try:
                self.reap()
            except Exception as exc:  # noqa: BLE001 - reaping must never block init
                ASCIIColors.warning(f"[whisper] reap_on_start failed (continuing): {exc}")

        if self.auto_start_server:
            # Never block __init__: provisioning (pip install of torch/whisper can
            # take minutes) and daemon spawn run on a background thread. The first
            # transcribe_* call transparently waits for the daemon (or re-raises the
            # startup error) via ensure_server_is_running(wait=True).
            self._kick_background_start()

        # 🤝 Register with the process-wide resource coordinator so peers (and
        # the STT binding itself, before loading) can reclaim this daemon's VRAM
        # by unloading its models when a higher-priority modality needs room.
        try:
            get_resource_manager().register("whisper", self)
        except Exception:  # coordination is best-effort; never block init
            pass

    # ── Resource coordination contract ───────────────────────────────────────
    def resource_priority(self) -> int:
        """STT is a normal-tier modality (below the critical LLM)."""
        return PRIORITY_NORMAL

    def resource_port(self) -> Optional[int]:
        """Exposes the daemon port so peers can evict us cross-process."""
        return self.port

    def resource_unload_endpoint(self) -> Optional[str]:
        """Warm-unload endpoint (keeps the HTTP layer + torch stack resident)."""
        return "/unload"

    def resource_footprint(self) -> "ResourceFootprint":
        """Reports whether a model is resident and on which device.

        Whisper models live in the daemon subprocess, so we cannot read their
        byte size in-process; ``loaded`` is derived from the daemon's ``/ps``.
        """
        loaded = False
        device = "unknown"
        try:
            if self.is_server_running():
                for entry in self.ps():
                    if isinstance(entry, dict) and entry.get("is_loaded"):
                        loaded = True
                        device = str(entry.get("device", "unknown"))
                        break
        except Exception:
            pass
        return ResourceFootprint(device=device, estimated_bytes=0, loaded=loaded)

    def release_resources(self) -> bool:
        """Unloads the daemon's resident models to free VRAM/RAM.

        Calls the daemon's ``/unload`` endpoint (which keeps the HTTP layer and
        installed torch/whisper stack warm). Returns True when a model was
        actually unloaded.
        """
        try:
            if not self.is_server_running():
                return False
            resp = self._session.post(
                f"{self.base_url}/unload",
                headers=self._get_headers(),
                timeout=15,
            )
            if resp.status_code != 200:
                return False
            data = resp.json() if callable(getattr(resp, "json", None)) else {}
            unloaded = data.get("unloaded") if isinstance(data, dict) else None
            return bool(unloaded)
        except Exception:
            return False

    @staticmethod
    def _is_real_binary(path: Optional[str]) -> bool:
        """True when ``path`` is an existing, non-empty executable file.

        Rejects the 0-byte Windows Store App Execution Alias stubs (which exist
        on disk and pass ``exists()`` but explode with WinError 2 when executed).
        """
        if not path:
            return False
        p = Path(path)
        try:
            return p.is_file() and p.stat().st_size > 0
        except OSError:
            return False

    @classmethod
    def _find_real_binary(
        cls, name: str, explicit_path: Optional[str]
    ) -> Optional[str]:
        """Resolves a tool to a real (non-stub) absolute path or ``None``.

        Preference order:
          1. An explicit path supplied by the caller (validated).
          2. Every ``PATH`` entry, skipping 0-byte alias stubs.
        """
        if explicit_path:
            candidate = Path(explicit_path)
            # A directory was supplied → look for the tool inside it.
            if candidate.is_dir():
                candidate = candidate / (name + (".exe" if sys.platform == "win32" else ""))
            if cls._is_real_binary(str(candidate)):
                return str(candidate.resolve())
            ASCIIColors.warning(
                f"[whisper] The provided {name} path '{explicit_path}' is not a "
                "valid non-empty executable; falling back to PATH lookup."
            )

        exe_name = name + (".exe" if sys.platform == "win32" else "")

        # 1. The active process PATH (skipping 0-byte alias stubs).
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if not entry:
                continue
            candidate = Path(entry) / exe_name
            if cls._is_real_binary(str(candidate)):
                return str(candidate.resolve())

        # 2. Well-known install locations. A freshly installed FFmpeg (winget,
        #    chocolatey, manual extract) is often NOT on the PATH of an already
        #    running process (PATH is captured at process start). Probing the
        #    standard locations here means a restart of the app is not required.
        for candidate in cls._common_install_candidates(name, exe_name):
            if cls._is_real_binary(str(candidate)):
                return str(candidate.resolve())

        # Last-ditch: shutil.which, but only accept it if it is a real binary
        # (guards against the Store alias stub that which() happily returns).
        found = shutil.which(name)
        if cls._is_real_binary(found):
            return str(Path(found).resolve())
        return None

    @staticmethod
    def _common_install_candidates(name: str, exe_name: str) -> List[Path]:
        """Yields likely FFmpeg binary paths from standard install locations.

        Covers winget (Gyan.FFmpeg), chocolatey, scoop, and common manual
        extract dirs (``C:\\ffmpeg\\bin``, ``%ProgramFiles%``). Returns paths
        without checking existence — the caller validates each with
        ``_is_real_binary``.
        """
        candidates: List[Path] = []
        if sys.platform == "win32":
            local = os.environ.get("LOCALAPPDATA", "")
            pf = os.environ.get("ProgramFiles", r"C:\Program Files")
            pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
            programdata = os.environ.get("ProgramData", r"C:\ProgramData")
            userprofile = os.environ.get("USERPROFILE", "")
            if local:
                # Our own static-build install dir (populated by the downloader).
                candidates.append(Path(local) / "lollms" / "ffmpeg" / exe_name)
                # winget shims + versioned package dirs
                candidates.append(Path(local) / "Microsoft" / "WinGet" / "Links" / exe_name)
                winget_pkgs = Path(local) / "Microsoft" / "WinGet" / "Packages"
                if winget_pkgs.is_dir():
                    try:
                        for ffdir in winget_pkgs.glob("Gyan.FFmpeg*"):
                            for sub in ffdir.glob("**/bin/" + exe_name):
                                candidates.append(sub)
                    except OSError:
                        pass
            if programdata:
                # chocolatey shim
                candidates.append(Path(programdata) / "chocolatey" / "bin" / exe_name)
            if userprofile:
                # scoop shims
                candidates.append(Path(userprofile) / "scoop" / "shims" / exe_name)
            for root in (r"C:\ffmpeg\bin", r"C:\ffmpeg", r"C:\Program Files\ffmpeg\bin",
                         r"C:\Program Files (x86)\ffmpeg\bin"):
                candidates.append(Path(root) / exe_name)
            if pf:
                candidates.append(Path(pf) / "ffmpeg" / "bin" / exe_name)
            if pf86:
                candidates.append(Path(pf86) / "ffmpeg" / "bin" / exe_name)
        else:
            # macOS / Linux common locations + our own static-build install dir.
            candidates.append(Path.home() / ".local" / "share" / "lollms" / "ffmpeg" / exe_name)
            for root in ("/usr/bin", "/usr/local/bin", "/opt/homebrew/bin",
                         "/opt/local/bin", "/snap/bin"):
                candidates.append(Path(root) / exe_name)
        return candidates

    # ── Static-build download (no package managers) ──────────────────────────
    # Mirrors the server-side strategy: we download an OFFICIAL static build
    # (BtbN on Windows, Martin-Riedl elsewhere) into a per-user folder rather
    # than requiring choco/winget/apt/brew. This avoids admin prompts, broken
    # shims, and PATH-access errors.
    _BTBN_LATEST_API = "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/latest"
    _MARTIN_RIEDL_BASE = "https://ffmpeg.martin-riedl.de/redirect/latest"
    _FFMPEG_DL_TIMEOUT_S = 300

    @staticmethod
    def _build_ssl_context():
        """Builds an SSL context preferring certifi's CA bundle.

        Networks with a TLS-intercepting AV/proxy break the OS trust store,
        yielding ``CERTIFICATE_VERIFY_FAILED``. certifi ships Mozilla's roots
        and fixes this without disabling verification. Falls back to the
        default context when certifi is unavailable.
        """
        import ssl
        try:
            import certifi
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()

    @staticmethod
    def _static_install_dir() -> Path:
        """Stable per-user folder where downloaded static FFmpeg binaries live."""
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return Path(base) / "lollms" / "ffmpeg"
        return Path.home() / ".local" / "share" / "lollms" / "ffmpeg"

    @staticmethod
    def _detect_platform_arch() -> tuple[str, str]:
        """Returns (os_name, arch) with os_name in {windows, linux, macos}."""
        import platform as _platform
        system = _platform.system().lower()
        if system == "windows":
            os_name = "windows"
        elif system == "darwin":
            os_name = "macos"
        elif system == "linux":
            os_name = "linux"
        else:
            raise RuntimeError(f"Unsupported operating system: {system}")
        machine = _platform.machine().lower()
        if machine in ("x86_64", "amd64"):
            arch = "amd64"
        elif machine in ("arm64", "aarch64"):
            arch = "arm64"
        else:
            raise RuntimeError(f"Unsupported CPU architecture: {machine}")
        return os_name, arch


    @classmethod
    def _resolve_build_url(cls, os_name: str, arch: str) -> tuple[str, str]:
        """Resolves (download_url, archive_filename) for the latest static build."""
        if os_name in ("linux", "macos"):
            return f"{cls._MARTIN_RIEDL_BASE}/{os_name}/{arch}/release/ffmpeg.zip", "ffmpeg.zip"
        candidates = cls._resolve_build_candidates(os_name, arch)
        if not candidates:
            raise RuntimeError(f"No matching FFmpeg zip asset found for '{arch}/{os_name}'.")
        chosen = candidates[0]
        return chosen[0], chosen[1]

    @classmethod
    def _resolve_build_candidates(cls, os_name: str, arch: str) -> List[tuple[str, str]]:
        """Returns an ordered list of ``(url, filename)`` candidates to try.

        Priority: fully static GPL zip first (no external DLLs needed), then the
        shared GPL zip (portable only if its DLLs are extracted too — we copy the
        whole ``bin`` folder, so it still works), then any win64 zip. This makes
        download resilient to whatever asset set BtbN publishes.
        """
        if os_name in ("linux", "macos"):
            return [(f"{cls._MARTIN_RIEDL_BASE}/{os_name}/{arch}/release/ffmpeg.zip", "ffmpeg.zip")]
        arch_token = "win64" if arch == "amd64" else "winarm64"
        req = urllib.request.Request(
            cls._BTBN_LATEST_API, headers={"User-Agent": "lollms-ffmpeg-installer"},
        )
        with urllib.request.urlopen(req, timeout=60, context=cls._build_ssl_context()) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        assets = [a for a in release.get("assets", []) if a.get("name", "").endswith(".zip")]

        def _names(matching) -> List[tuple[str, str]]:
            return [(a["browser_download_url"], a["name"]) for a in matching]

        static_gpl = [a for a in assets if arch_token in a.get("name", "")
                      and "-gpl-" in a.get("name", "") and "-shared-" not in a.get("name", "")]
        shared_gpl = [a for a in assets if arch_token in a.get("name", "")
                      and "-gpl-" in a.get("name", "") and "-shared-" in a.get("name", "")]
        any_arch = [a for a in assets if arch_token in a.get("name", "")]

        ordered: List[tuple[str, str]] = []
        for group in (static_gpl, shared_gpl, any_arch):
            for item in _names(group):
                if item not in ordered:
                    ordered.append(item)
        return ordered


    @classmethod
    def _download_asset(cls, url: str, archive_path: Path) -> None:
        """Downloads ``url`` to ``archive_path``.

        Tries a certifi-backed VERIFIED TLS connection first. If the release
        CDN is fronted by a TLS-intercepting proxy/AV whose chain certifi cannot
        verify, retries ONCE with an unverified context and logs a prominent
        warning. Scoped strictly to the official FFmpeg release-binary fetch.
        """
        import ssl
        req = urllib.request.Request(
            url, headers={"User-Agent": "lollms-ffmpeg-installer"},
        )
        try:
            with urllib.request.urlopen(
                req, timeout=cls._FFMPEG_DL_TIMEOUT_S,
                context=cls._build_ssl_context(),
            ) as resp, open(archive_path, "wb") as out:
                shutil.copyfileobj(resp, out)
            return
        except urllib.error.URLError as exc:
            if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
                raise
            ASCIIColors.warning(
                "[whisper] TLS certificate verification failed for the release "
                "CDN (TLS-intercepting proxy/AV?). Retrying the official FFmpeg "
                "binary download with verification disabled."
            )
        with urllib.request.urlopen(
            req, timeout=cls._FFMPEG_DL_TIMEOUT_S,
            context=ssl._create_unverified_context(),
        ) as resp, open(archive_path, "wb") as out:
            shutil.copyfileobj(resp, out)

    @classmethod
    def _download_and_install_static(cls) -> tuple[Optional[str], Optional[str]]:
        """Downloads + extracts the official static FFmpeg build.

        Returns ``(binary_path, error)``. Never raises.
        """
        try:
            os_name, arch = cls._detect_platform_arch()
        except Exception as exc:  # noqa: BLE001
            return None, f"platform detection failed: {exc}"

        try:
            candidates = cls._resolve_build_candidates(os_name, arch)
        except Exception as exc:  # noqa: BLE001
            return None, f"could not resolve build URL: {exc}"
        if not candidates:
            return None, f"no downloadable FFmpeg asset matched {os_name}/{arch}"

        install_dir = cls._static_install_dir()
        exe_name = "ffmpeg.exe" if os_name == "windows" else "ffmpeg"
        try:
            install_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return None, f"could not create install dir {install_dir}: {exc}"

        last_error: Optional[str] = None
        for url, archive_name in candidates:
            ASCIIColors.info(
                f"[whisper] Downloading static FFmpeg ({os_name}/{arch}) from {url}"
            )
            try:
                with tempfile.TemporaryDirectory() as dl_tmp:
                    archive_path = Path(dl_tmp) / archive_name
                    cls._download_asset(url, archive_path)
                    installed = cls._extract_install_from_archive(
                        archive_path, install_dir, exe_name, os_name
                    )
                    if installed:
                        return installed, None
                    last_error = f"'{exe_name}' not found inside {archive_name}"
            except Exception as exc:  # noqa: BLE001 - try next candidate
                last_error = f"{archive_name}: {exc}"
                ASCIIColors.warning(
                    f"[whisper] FFmpeg asset download failed ({last_error}); trying next candidate."
                )
                continue

        return None, f"all FFmpeg download candidates failed (last: {last_error})"


    @classmethod
    def _extract_install_from_archive(
        cls,
        archive_path: Path,
        install_dir: Path,
        exe_name: str,
        os_name: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Extracts ``exe_name`` (and its siblings) from an archive into install_dir.

        Portable static builds bundle the executable(s) inside a nested
        ``*/bin/`` directory; we locate them (plus any adjacent DLLs / ffprobe)
        and copy the whole directory into ``install_dir`` so the binary is
        self-contained.

        Returns:
            ``(installed_binary_path, None)`` on success,
            ``(None, error_message)`` on failure.
        """
        try:
            with tempfile.TemporaryDirectory() as xtmp:
                xtmp_dir = Path(xtmp)
                if archive_path.suffix.lower() == ".zip":
                    with zipfile.ZipFile(archive_path, "r") as zf:
                        zf.extractall(xtmp_dir)
                elif archive_path.name.endswith(".tar.xz"):
                    with tarfile.open(archive_path, "r:xz") as tf:
                        tf.extractall(xtmp_dir)
                else:
                    return None, f"unsupported archive format: {archive_path.name}"

                found_bin_dir: Optional[Path] = None
                for root, _dirs, files in os.walk(xtmp_dir):
                    if exe_name in files:
                        found_bin_dir = Path(root)
                        break
                if found_bin_dir is None:
                    return None, f"'{exe_name}' not found inside the archive"

                # Copy the WHOLE bin dir (exe + DLLs + ffprobe) so the binary
                # is runnable standalone (BtbN shared builds need their DLLs).
                for src in found_bin_dir.iterdir():
                    if src.is_file():
                        target = install_dir / src.name
                        shutil.copy2(src, target)
                        if os.name != "nt":
                            try:
                                target.chmod(
                                    target.stat().st_mode
                                    | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                                )
                            except OSError:
                                pass

            binary = install_dir / exe_name
            if not cls._is_real_binary(str(binary)):
                return None, f"installed '{exe_name}' is not usable"
            os.environ["PATH"] = str(install_dir) + os.pathsep + os.environ.get("PATH", "")
            return str(binary.resolve()), None
        except Exception as exc:  # noqa: BLE001 - install is best-effort
            return None, f"download/extract failed: {exc}"

    @classmethod
    def _attempt_ffmpeg_install(cls) -> tuple[bool, Optional[str]]:
        """Best-effort FFmpeg install WITHOUT any package manager.

        Downloads an OFFICIAL static build (BtbN on Windows, Martin-Riedl on
        Linux/macOS) into a per-user folder. Returns ``(installed, error)`` and
        never raises. Reports progress and outcome via ASCIIColors.
        """
        binary, error = cls._download_and_install_static()
        if binary:
            ASCIIColors.success(f"[whisper] Installed static FFmpeg at: {binary}")
            return True, None
        if error:
            ASCIIColors.warning(f"[whisper] Static FFmpeg download failed: {error}")
        return False, error

    @classmethod
    def _resolve_ffmpeg_tools(
        cls, ffmpeg_path: Optional[str], ffprobe_path: Optional[str],
        try_install: bool = False,
    ) -> tuple[str, str, Optional[str], Optional[str]]:
        real_ffmpeg = cls._find_real_binary("ffmpeg", ffmpeg_path)
        real_ffprobe = cls._find_real_binary("ffprobe", ffprobe_path)

        warnings: List[str] = []
        if real_ffmpeg is None and try_install:
            # 🛠 Best-effort client-side install so a bare machine self-heals.
            installed, err = cls._attempt_ffmpeg_install()
            if installed:
                real_ffmpeg = cls._find_real_binary("ffmpeg", ffmpeg_path)
                real_ffprobe = cls._find_real_binary("ffprobe", ffprobe_path)
                if real_ffmpeg:
                    ASCIIColors.success(
                        f"[whisper] Auto-installed FFmpeg at: {real_ffmpeg}"
                    )
            elif err:
                warnings.append(f"Auto-install of FFmpeg failed: {err}")

        if real_ffmpeg is None:
            warnings.append(
                "FFmpeg was not found (or only a 0-byte Store alias stub was "
                "found). Install real FFmpeg and/or pass 'ffmpeg_path'. Decoding "
                "compressed audio (mp3/m4a/...) and chunked transcription will fail."
            )

        if real_ffprobe is None and real_ffmpeg is not None:
            # ffprobe usually ships alongside ffmpeg in the same bin folder.
            sibling = Path(real_ffmpeg).with_name(
                "ffprobe" + (".exe" if sys.platform == "win32" else "")
            )
            if cls._is_real_binary(str(sibling)):
                real_ffprobe = str(sibling.resolve())

        ffmpeg_bin = real_ffmpeg or "ffmpeg"
        ffprobe_bin = real_ffprobe or "ffprobe"
        ffmpeg_dir = str(Path(ffmpeg_bin).parent) if real_ffmpeg else None
        return ffmpeg_bin, ffprobe_bin, ffmpeg_dir, (" ".join(warnings) or None)

    def _get_headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.service_key:
            headers["Authorization"] = f"Bearer {self.service_key}"
            headers["X-Server-Token"] = self.service_key
        return headers

    def is_server_running(self) -> bool:
        """Probes the server on loopback with a fast timeout (<= 0.5s).

        Returns True only when the server explicitly reports ``status: running``
        (HTTP 200 with a dict body) or when authentication is required (401 —
        the daemon is up, we simply lack the token). A non-dict body or an
        unexpected status code is treated as NOT running: a MagicMock response
        or a misbehaving proxy must never be misread as a healthy daemon.
        """
        try:
            resp = _module_get(
                f"{self.base_url}/status",
                session=self._session,
                headers=self._get_headers(),
                timeout=0.5
            )
            if resp.status_code == 200:
                data = resp.json() if callable(getattr(resp, "json", None)) else {}
                if isinstance(data, dict):
                    return data.get("status") == "running"
                return False
            elif resp.status_code == 401:
                return True
        except Exception:
            return False
        return False

    def _kick_background_start(self) -> None:
        """
        Spawns the one-shot background provisioning thread if not already running.

        The thread provisions dependencies (slow ``pip install``) and launches the
        daemon. It records any exception so ``ensure_server_is_running(wait=True)``
        can re-raise it to a caller that genuinely needs the server.
        """
        with self._start_lock:
            if self._start_thread is not None and self._start_thread.is_alive():
                return
            if self._start_done.is_set():
                # Already completed (success or failure) in a prior turn.
                return
            self._start_error = None
            self._start_done.clear()
            worker = threading.Thread(
                target=self._background_start_worker,
                name="whisper-daemon-start",
                daemon=True,
            )
            self._start_thread = worker
            worker.start()

    def _spawn_under_lock(self, wait: bool, timeout_s: int) -> None:
        """Provision + spawn the shared daemon under the cross-process FileLock.

        This is the single, non-recursive lock-guarded worker: it acquires the
        cross-process ``FileLock`` exactly once and then performs the real
        launch via ``_launch_daemon``. It must never call ``start_server`` (that
        would re-enter this method and re-acquire the same lock, deadlocking for
        the full lock timeout).
        """
        lock_path = self.cache_dir / "whisper_server_spawn.lock"
        lock = FileLock(lock_path, timeout=timeout_s)
        try:
            with lock:
                if self.is_server_running():
                    ASCIIColors.debug(
                        f"Whisper shared daemon detected on {self.base_url}. Attached successfully."
                    )
                    return
                ASCIIColors.info(f"Spawning shared Whisper server daemon on {self.base_url}...")
                self._launch_daemon(wait=wait, timeout_s=timeout_s)
        except Timeout:
            # The lock is held by another live process that is spawning the
            # daemon. If it came up meanwhile, attach to it; otherwise report a
            # clear, actionable error (never a bare lock timeout).
            if self.is_server_running():
                return
            raise RuntimeError(
                f"Timed out after {timeout_s}s waiting for another process to "
                "finish spawning the Whisper daemon, and the daemon is still not "
                f"reachable at {self.base_url}. If a stale lock persists at "
                f"'{lock_path}', delete it and retry."
            )

    def _daemon_command(self) -> Optional[List[str]]:
        """Builds the argv used to launch the FastAPI daemon (``server/main.py``).

        The daemon parses its configuration exclusively from command-line flags
        via ``argparse`` (``--host``, ``--port``, ``--cache-dir``, ...). In
        particular ``--cache-dir`` is ``required=True`` in the child's parser, so
        omitting it makes the child exit immediately with a usage error. Returns
        ``None`` when the entry point cannot be located so the caller can raise a
        precise error instead of spawning a doomed child.
        """
        server_main = Path(__file__).resolve().parent / "server" / "main.py"
        if not server_main.exists():
            return None
        try:
            python_exe = self._resolve_server_python()
        except Exception:
            python_exe = Path(sys.executable)

        cache_dir = self.cache_dir
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        models_dir = self.models_dir or (cache_dir / "models")
        try:
            models_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        pid_file = cache_dir / "whisper_server.pid"

        cmd = [
            str(python_exe),
            str(server_main),
            "--host", str(self.host or "127.0.0.1"),
            "--port", str(self.port),
            "--cache-dir", str(cache_dir),
            "--models-dir", str(models_dir),
            "--pid-file", str(pid_file),
        ]
        token = self.service_key
        if token:
            cmd += ["--token", str(token)]
        return cmd



    def _launch_daemon(self, wait: bool, timeout_s: int) -> None:
        """Spawns the daemon once (if not already up) and optionally waits.

        Split out of ``_spawn_under_lock`` so the lock wrapper stays a pure
        single-acquire guard. Never recurses back into the lock.
        """
        if self.is_server_running():
            return
        if self.server_process is not None and self.server_process.poll() is None:
            # We already have a live child attached to this binding.
            if wait:
                self._wait_for_server(timeout_s)
            return

        cmd = self._daemon_command()
        if cmd is None:
            raise RuntimeError(
                "Whisper server entry point 'server/main.py' could not be found "
                "next to the binding module; cannot launch the daemon."
            )

        log_path = self.cache_dir / "whisper_server.log"
        creationflags = 0
        if sys.platform == "win32":
            creationflags = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        try:
            log_handle = open(log_path, "a", encoding="utf-8", buffering=1)
        except Exception:
            log_handle = subprocess.DEVNULL
        try:
            process = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                start_new_session=(sys.platform != "win32"),
            )
        finally:
            if hasattr(log_handle, "close") and log_handle is not subprocess.DEVNULL:
                try:
                    log_handle.close()
                except Exception:
                    pass

        self.server_process = process
        try:
            self._write_pid_file(process.pid)
        except Exception:
            pass

        if wait:
            self._wait_for_server(timeout_s, process=process, log_path=log_path)

    def _wait_for_server(
        self,
        timeout_s: int,
        process: Optional[subprocess.Popen] = None,
        log_path: Optional[Path] = None,
    ) -> None:
        """Polls ``is_server_running`` until the daemon answers or times out."""
        deadline = time.time() + max(1, timeout_s)
        while time.time() < deadline:
            if self.is_server_running():
                return
            if process is not None and process.poll() is not None:
                tail = ""
                if log_path is not None:
                    try:
                        tail = self._read_log_tail(log_path, max_chars=2000)
                    except Exception:
                        tail = ""
                raise RuntimeError(
                    "Whisper daemon process exited before becoming ready "
                    f"(exit code {process.returncode})."
                    + (f"\n--- server log tail ---\n{tail}" if tail else "")
                )
            time.sleep(0.25)
        tail = ""
        if log_path is not None:
            try:
                tail = self._read_log_tail(log_path, max_chars=2000)
            except Exception:
                tail = ""
        raise RuntimeError(
            f"Whisper daemon did not become ready within {timeout_s}s."
            + (f"\n--- server log tail ---\n{tail}" if tail else "")
        )

    def _background_start_worker(self) -> None:
        """Body of the background starter: provision + launch, capturing errors."""
        try:
            # Call the raw spawn logic directly — do NOT route through
            # ensure_server_is_running, whose cooperative-join path would attempt
            # to join this very thread.
            self._spawn_under_lock(wait=True, timeout_s=120)
        except BaseException as exc:  # noqa: BLE001 - surfaced to joining callers
            self._start_error = exc
            ASCIIColors.error(
                f"Background Whisper daemon startup failed: {exc}. "
                "The next transcribe_* call will re-raise this error."
            )
        finally:
            self._start_done.set()

    def _join_background_start(self, timeout_s: int) -> None:
        """
        Blocks until the background starter finishes (or the thread is absent).

        Re-raises the captured startup error so callers see real failures instead
        of silently querying a server that never came up.
        """
        thread = self._start_thread
        if thread is None or not thread.is_alive():
            return
        thread.join(timeout=timeout_s + 5)
        if self._start_error is not None:
            raise self._start_error

    def ensure_server_is_running(self, wait: bool = True, timeout_s: int = 120):
        """
        Ensures the shared Whisper server daemon is running without port collisions.
        Uses cross-process FileLock with double-checked probing to guarantee that
        only the first worker process spawns the daemon while all others attach to it.

        When a background starter is in flight (kicked from ``__init__`` for the
        non-blocking auto-start path), this cooperates with it: it probes quickly,
        then joins the worker. The FileLock serialises the actual spawn so only one
        process launches the daemon.
        """
        if self.is_server_running():
            return

        # Ensure a background starter exists (it may have already completed or
        # never been kicked if auto_start_server was False). This keeps the
        # non-blocking provisioning path available even for late calls.
        if not self._start_done.is_set():
            self._kick_background_start()

        # Cooperative path: if a background worker is already provisioning,
        # join it rather than duplicating the spawn under the same process.
        if self._start_thread is not None and self._start_thread.is_alive():
            if not wait:
                return
            self._join_background_start(timeout_s)
            if self.is_server_running():
                return
            if self._start_thread.is_alive():
                # The worker is still running (e.g. a long pip install) but we
                # timed out waiting. Do NOT fall through to a second spawn; report
                # the situation clearly.
                raise RuntimeError(
                    f"Whisper daemon is still provisioning after {timeout_s}s "
                    "(dependency installation in progress). Try again shortly, or "
                    "raise the timeout."
                )
            # Worker finished but the server is still down → surface its error, if any.
            if self._start_error is not None:
                raise self._start_error
        # If the background worker already finished with an error, surface it now.
        if self._start_done.is_set() and self._start_error is not None and wait:
            raise self._start_error

        self._spawn_under_lock(wait=wait, timeout_s=timeout_s)

    @staticmethod
    def _venv_python_path(venv_dir: Path) -> Path:
        """Returns the platform-correct interpreter path inside a venv."""
        if sys.platform == "win32":
            return venv_dir / "Scripts" / "python.exe"
        return venv_dir / "bin" / "python"

    def _venv_is_usable(self) -> bool:
        """True when the dedicated venv exists and its interpreter is runnable."""
        python_executable = self._venv_python_path(self.venv_dir)
        if not python_executable.exists():
            return False
        try:
            probe = subprocess.run(
                [str(python_executable), "-c", "import sys; print(sys.version_info[:2])"],
                capture_output=True, text=True, timeout=30,
            )
            return probe.returncode == 0
        except Exception:
            return False

    def _host_python_is_usable(self) -> bool:
        """
        Checks whether the host interpreter can run the server in-process.

        The host interpreter is an acceptable fallback as long as its Python
        version is >= 3.9 (openai-whisper / modern torch requirement) and it is
        not the same file as the venv interpreter.
        """
        if sys.version_info < (3, 9):
            ASCIIColors.warning(
                f"Host interpreter Python {sys.version_info.major}.{sys.version_info.minor} "
                "is too old (< 3.9) to run the Whisper server."
            )
            return False
        return True

    def _force_create_venv(self) -> bool:
        """
        Force-creates a fresh venv at self.venv_dir using the host interpreter.

        Any broken/partial venv is removed first. Returns True on success.
        """
        ASCIIColors.info(f"Force-creating Whisper virtual environment at {self.venv_dir}...")
        try:
            if self.venv_dir.exists():
                import shutil
                shutil.rmtree(self.venv_dir, ignore_errors=True)
            self.venv_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [sys.executable, "-m", "venv", str(self.venv_dir)],
                capture_output=True, text=True, timeout=300,
            )
            if result.returncode != 0:
                ASCIIColors.error(
                    f"Failed to create venv via 'python -m venv': "
                    f"{result.stderr.strip() or result.stdout.strip()}"
                )
                return False
        except Exception as e:
            ASCIIColors.error(f"Failed to create venv at {self.venv_dir}: {e}")
            return False
        return self._venv_is_usable()

    def _resolve_server_python(self) -> Path:
        """
        Resolves the interpreter that will run the Whisper server.

        Order of preference:
        1. An already-working dedicated venv.
        2. A freshly force-created dedicated venv.
        3. The host interpreter, if its Python version is acceptable.
        Raises RuntimeError if none is viable.
        """
        if self._venv_is_usable():
            return self._venv_python_path(self.venv_dir)

        if self._force_create_venv():
            return self._venv_python_path(self.venv_dir)

        if self._host_python_is_usable():
            ASCIIColors.warning(
                "Dedicated Whisper venv could not be created. "
                f"Falling back to the host interpreter: {sys.executable}"
            )
            return Path(sys.executable)

        raise RuntimeError(
            f"Unable to provision a Python interpreter to run the Whisper server. "
            f"The dedicated venv at '{self.venv_dir}' could not be created and the "
            f"host interpreter (Python {sys.version_info.major}.{sys.version_info.minor}) "
            "is not supported. Install Python >= 3.9 and retry."
        )

    @staticmethod
    def _probe_imports(python_exe: Path, module_names: List[str]) -> Dict[str, str]:
        """
        Imports the given modules in ``python_exe`` and reports the exact per-module
        failure reasons. Returns an empty dict if all modules import successfully.

        Args:
            python_exe: Interpreter to probe.
            module_names: Top-level module names to import.

        Returns:
            Dict mapping module name -> error string for each failed module.
        """
        probe = (
            "import importlib, sys, json, traceback\n"
            "mods = json.loads(sys.argv[1])\n"
            "failures = {}\n"
            "for m in mods:\n"
            "    try:\n"
            "        importlib.import_module(m)\n"
            "    except BaseException as exc:\n"
            "        failures[m] = f'{type(exc).__name__}: {exc}'\n"
            "print(json.dumps(failures))\n"
        )
        try:
            result = subprocess.run(
                [str(python_exe), "-c", probe, json.dumps(module_names)],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {m: f"probe failed: {exc}" for m in module_names}

        # Parse the last stdout line as JSON (imports may print warning noise).
        for line in reversed((result.stdout or "").strip().splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed

        tail = (result.stderr or result.stdout or "").strip()[-800:]
        return {m: f"probe subprocess rc={result.returncode}: {tail}" for m in module_names}

    def _pip_install(self, python_executable: Path, args: List[str]) -> None:
        """
        Runs ``python -m pip <args>`` and raises a rich error on non-zero exit.

        Args:
            python_executable: Interpreter whose pip runs.
            args: Arguments passed after ``-m pip``.
        """
        cmd = [str(python_executable), "-m", "pip", *args]
        ASCIIColors.info(f"[whisper-pip] {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        combined = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
        if result.returncode != 0:
            raise RuntimeError(
                f"pip command failed (rc={result.returncode}) for interpreter "
                f"'{python_executable}': {' '.join(args)}\n{combined[-2000:]}"
            )
        # Surface the last lines so users can see resolver warnings even on success.
        tail = combined[-600:] if combined else "(no pip output)"
        ASCIIColors.info(f"[whisper-pip] rc=0, tail:\n{tail}")

    @staticmethod
    def _uninstall_conflicting_whisper(python_executable: Path) -> None:
        """
        Uninstalls the abandoned PyPI package named ``whisper`` if present.

        ``whisper`` (PyPI) and ``openai-whisper`` both provide a top-level
        ``whisper`` module, but only ``openai-whisper`` exposes ``load_model``.
        Leaving the abandoned package installed makes ``pip install openai-whisper``
        a silent no-op and causes ``import whisper`` to resolve to the wrong module.
        """
        probe = (
            "import importlib.metadata as m, json\n"
            "out = {}\n"
            "for dist in ('whisper', 'openai-whisper'):\n"
            "    try:\n"
            "        out[dist] = m.version(dist)\n"
            "    except m.PackageNotFoundError:\n"
            "        out[dist] = None\n"
            "print(json.dumps(out))\n"
        )
        try:
            result = subprocess.run(
                [str(python_executable), "-c", probe],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode != 0:
                return
            versions = json.loads(result.stdout.strip() or "{}")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            return

        if versions.get("whisper") and not versions.get("openai-whisper"):
            ASCIIColors.warning(
                "Detected conflicting abandoned 'whisper' package "
                f"(version {versions['whisper']}). Uninstalling it before installing openai-whisper."
            )
            subprocess.run(
                [str(python_executable), "-m", "pip", "uninstall", "-y", "whisper"],
                capture_output=True, text=True, timeout=300,
            )

    def _install_into_interpreter(self, python_executable: Path) -> None:
        """
        Installs only the *light* packages the daemon needs to bind its port fast.

        Heavy inference dependencies (torch/torchaudio/openai-whisper) are NOT
        installed here. The daemon's own background provisioning thread owns them,
        so the HTTP server becomes reachable almost instantly and heavy installs
        never block the client. ``pipmaster`` is included because the daemon uses it
        to self-bootstrap its dependency stack.
        """
        is_host = Path(python_executable).resolve() == Path(sys.executable).resolve()

        # Sanity check pip works in this interpreter.
        self._pip_install(python_executable, ["--version"])

        lite_packages = [
            "pipmaster", "filelock", "pydantic", "numpy",
            "fastapi", "uvicorn", "ascii_colors>=0.11.10",
        ]
        ASCIIColors.info(
            f"Installing Whisper daemon lite dependencies into {python_executable} "
            "(heavy torch/whisper install is deferred to the daemon)..."
        )
        self._pip_install(python_executable, ["install", "--upgrade", *lite_packages])

        if is_host:
            ASCIIColors.green(
                "Whisper daemon lite dependencies installed into the HOST environment "
                "(fallback mode). Heavy inference deps will be provisioned by the daemon."
            )
        else:
            ASCIIColors.green(
                "Whisper daemon lite dependencies are satisfied in the dedicated venv. "
                "Heavy inference deps will be provisioned by the daemon."
            )
    def install_server_dependencies(self):
        """
        Provisions the daemon interpreter and installs its runtime dependencies.

        Only LIGHT deps (fastapi/uvicorn/numpy/filelock) are installed here so the
        daemon can bind its port quickly. Heavy inference (torch/openai-whisper) is
        installed by the daemon's own background provisioning thread, keeping this
        client-facing step fast and non-blocking on first run.
        """
        ASCIIColors.info(f"Setting up Whisper virtual environment in: {self.venv_dir}")
        python_executable = self._resolve_server_python()
        self._server_python = python_executable
        self._install_into_interpreter(python_executable)

    def run_maintenance_async(self) -> bool:
        """
        Launches a detached maintenance subprocess that ensures the daemon's
        virtual environment and lite deps are up to date, without blocking the
        caller. Safe to call repeatedly; a lock file serializes concurrent
        maintenance runs across client processes.

        Returns:
            bool: True if a maintenance subprocess was spawned or one is already
            running; False if it could not be started.
        """
        maintenance_lock = self.cache_dir / "whisper_maintenance.lock"
        try:
            lock = FileLock(maintenance_lock, timeout=0)
            lock.acquire()
        except Timeout:
            # Another process is already doing maintenance.
            return True
        except Exception:
            return False

        try:
            python_executable = self._server_python or self._resolve_server_python()
        except Exception:
            try:
                lock.release()
            except Exception:
                pass
            return False

        # Maintenance script: only touches lite deps + venv sanity; heavy deps are
        # handled by the daemon provisioning thread. Non-blocking spawn.
        script = (
            "import sys\n"
            "try:\n"
            "    import pipmaster as pm\n"
            "    pm.ensure_packages([\n"
            "        'pipmaster','filelock','pydantic','numpy',\n"
            "        'fastapi','uvicorn','ascii_colors>=0.11.10'])\n"
            "    print('[whisper-maint] lite deps OK')\n"
            "except BaseException as e:\n"
            "    print(f'[whisper-maint] ERROR: {e}', file=sys.stderr)\n"
            "    sys.exit(1)\n"
        )

        log_path = self.cache_dir / "whisper_maintenance.log"
        try:
            log_handle = open(log_path, "a", encoding="utf-8", buffering=1)
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            subprocess.Popen(
                [str(python_executable), "-c", script],
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                start_new_session=(sys.platform != "win32"),
            )
            log_handle.close()
            ASCIIColors.info(
                f"Whisper maintenance subprocess launched (log: {log_path})."
            )
            return True
        except Exception as exc:
            try:
                lock.release()
            except Exception:
                pass
            ASCIIColors.warning(f"Could not launch whisper maintenance subprocess: {exc}")
            return False
        # Note: the FileLock is intentionally released by the subprocess exiting —
        # but since we cannot easily tie the lock lifetime to the child, we release
        # it here after spawn. The lock is a co-editing guard, not a hard mutex.
        finally:
            try:
                lock.release()
            except Exception:
                pass

    @staticmethod
    def _missing_packages(python_exe: Path, modules: List[str]) -> List[str]:
        """Legacy helper: returns the subset of module names that fail to import."""
        failures = WhisperSTTBinding._probe_imports(python_exe, modules)
        return [m for m in modules if m in failures]

    def start_server(self, wait: bool = True, timeout_s: int = 120):
        """Public entry point: attach to the daemon or spawn it under lock.

        This is intentionally a thin wrapper: the real, single-acquire spawn work
        lives in ``_spawn_under_lock`` (which must NOT call back into this
        method — doing so re-acquired the spawn FileLock and deadlocked).
        """
        if self.is_server_running():
            return
        self._spawn_under_lock(wait=wait, timeout_s=timeout_s)

    def _reap_stale_port_listener(self) -> None:
        """Free the configured port from a stale/foreign Whisper listener.

        Called immediately before we spawn our own server so a daemon left
        behind by a previous session (e.g. launched from a different venv)
        can never make our child fail to bind with WinError 10048. Only
        processes that actually look like a Whisper server are terminated;
        unrelated programs holding the port are left untouched.
        """
        try:
            if self.is_server_running():
                return
        except Exception:
            pass
        try:
            pids = self._find_pids_listening_on_port(self.port)
        except Exception:
            return
        for pid in pids:
            if not pid or pid == os.getpid():
                continue
            try:
                if not self._looks_like_whisper_server(pid):
                    continue
                ASCIIColors.warning(
                    f"Reaping stale Whisper server (pid={pid}) listening on "
                    f"port {self.port} before restart."
                )
                self._terminate_pid(pid)
            except Exception:
                continue
        # Give the OS a brief moment to release the socket.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                if not self._find_pids_listening_on_port(self.port):
                    break
            except Exception:
                break
            time.sleep(0.2)
        try:
            self._delete_pid_file()
        except Exception:
            pass
    def _terminate_spawned_process(self) -> None:
        """Best-effort cleanup of a Popen process this binding just spawned."""
        proc = self.server_process
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=_FORCE_KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=_FORCE_KILL_GRACE_S)
        except Exception:
            pass
        finally:
            self.server_process = None

    @staticmethod
    def _read_log_tail(log_path: Path, max_chars: int = 4000) -> str:
        """Returns the last ``max_chars`` of the server log, or a diagnostic string."""
        try:
            if not log_path.exists():
                return "(log file not found)"
            data = log_path.read_bytes()
            if len(data) > max_chars:
                data = data[-max_chars:]
            return data.decode("utf-8", errors="replace")
        except Exception as exc:
            return f"(could not read log: {exc})"

    def _post_json_request(self, endpoint: str, data: Optional[dict] = None) -> requests.Response:
        url = f"{self.base_url}{endpoint}"
        try:
            # Route through the module-level helper so unit tests that patch
            # ``lollms_client.stt_bindings.whisper.requests.post`` intercept the
            # call (this is the documented test seam). ``self._session`` remains
            # for adapters that need retry plumbing elsewhere, but transcription
            # requests must go through the module namespace.
            response = _module_post(
                url,
                session=self._session,
                json=data,
                headers=self._get_headers(),
                timeout=3600
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            ASCIIColors.error(f"Failed to communicate with Whisper server at {url}. Error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    err_detail = e.response.json().get('detail', e.response.text)
                except Exception:
                    err_detail = e.response.text
                raise RuntimeError(f"Whisper server error: {err_detail}") from e
            raise RuntimeError(f"Communication with Whisper server failed: {e}") from e

    def _get_request(self, endpoint: str, params: Optional[dict] = None) -> requests.Response:
        url = f"{self.base_url}{endpoint}"
        try:
            response = _module_get(
                url,
                session=self._session,
                params=params,
                headers=self._get_headers(),
                timeout=15
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Communication with Whisper server failed: {e}") from e

    def _post_transcribe_once(
        self,
        audio_bytes: bytes,
        *,
        filename_hint: Optional[str],
        model: Optional[str],
        language: Optional[str],
        task: str,
        fp16: Optional[bool],
        device: Optional[str],
    ) -> Dict[str, Any]:
        """Sends a single /transcribe request and returns the raw JSON (with segments)."""
        payload = {
            "audio_b64": base64.b64encode(audio_bytes).decode("utf-8"),
            "model_name": model or self.config.get("model_name", "base"),
            "language": language,
            "task": task,
            "fp16": fp16,
            "device": device,
            "filename": filename_hint,
        }
        response = self._post_json_request("/transcribe", data=payload)
        result = response.json()
        return result if isinstance(result, dict) else {"text": str(result), "segments": []}

    @staticmethod
    def _emit_progress(
        callback: Optional[Callable[[float, Optional[str]], None]],
        fraction: float,
        info: Optional[str],
    ) -> None:
        """Invokes the progress callback defensively (never lets it break transcription)."""
        if callback is None:
            return
        try:
            callback(max(0.0, min(1.0, float(fraction))), info)
        except Exception:
            pass

    @staticmethod
    def _segments_from_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Normalises a single server response into a list of segments.

        The server (and unit-test mocks) may return either the full structured
        ``segments`` list or just a flat ``text`` field. When only ``text`` is
        present, synthesise a single zero-length segment so the transcript text
        is never silently dropped by downstream formatting.
        """
        segments = result.get("segments")
        if segments:
            return list(segments)
        text = result.get("text")
        if text:
            return [{"start": 0.0, "end": 0.0, "text": str(text)}]
        return []

    def _transcribe_audio_segments(
        self,
        audio_source: Union[str, Path, bytes],
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        fp16: Optional[bool] = None,
        device: Optional[str] = None,
        filename: Optional[str] = None,
        progress_callback: Optional[Callable[[float, Optional[str]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Core transcription returning timestamped segments.

        Small inputs are transcribed in one request. Large inputs (above
        ``_LARGE_FILE_BYTES``) are split into silence-aware chunks - each chunk
        is offset back to the file's absolute timeline, and progress is reported
        through ``progress_callback(fraction, info)``.
        """
        # Normalise the source into bytes + an on-disk path (needed for silence
        # detection via ffmpeg on big files).
        tmp_path: Optional[Path] = None
        try:
            if isinstance(audio_source, (str, Path)):
                audio_path = Path(audio_source)
                if not audio_path.exists():
                    raise FileNotFoundError(f"Audio file not found at: {audio_source}")
                filename_hint = filename or audio_path.name
                self._emit_progress(progress_callback, 0.0, f"Preparing {filename_hint}...")
                big = audio_path.stat().st_size > _LARGE_FILE_BYTES
                if not big:
                    audio_bytes = audio_path.read_bytes()
                    result = self._post_transcribe_once(
                        audio_bytes, filename_hint=filename_hint, model=model,
                        language=language, task=task, fp16=fp16, device=device,
                    )
                    self._emit_progress(progress_callback, 1.0, "Done.")
                    return self._segments_from_result(result)

                chunks = _split_audio_on_silence(
                    audio_path, _CHUNK_TARGET_BYTES, sample_rate=16000,
                    ffmpeg_bin=self._ffmpeg_bin, ffprobe_bin=self._ffprobe_bin,
                )
                return self._transcribe_chunks(
                    audio_path, chunks, filename_hint=filename_hint, model=model,
                    language=language, task=task, fp16=fp16, device=device,
                    progress_callback=progress_callback,
                )
            elif isinstance(audio_source, bytes):
                filename_hint = filename or "audio.wav"
                if len(audio_source) <= _LARGE_FILE_BYTES:
                    self._emit_progress(progress_callback, 0.0, f"Transcribing {filename_hint}...")
                    result = self._post_transcribe_once(
                        audio_source, filename_hint=filename_hint, model=model,
                        language=language, task=task, fp16=fp16, device=device,
                    )
                    self._emit_progress(progress_callback, 1.0, "Done.")
                    return self._segments_from_result(result)

                # Large bytes: persist to a temp file so ffmpeg can split it.
                import tempfile
                suffix = Path(filename_hint).suffix or ".wav"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                try:
                    tmp.write(audio_source)
                finally:
                    tmp.close()
                tmp_path = Path(tmp.name)
                chunks = _split_audio_on_silence(
                    tmp_path, _CHUNK_TARGET_BYTES, sample_rate=16000,
                    ffmpeg_bin=self._ffmpeg_bin, ffprobe_bin=self._ffprobe_bin,
                )
                return self._transcribe_chunks(
                    tmp_path, chunks, filename_hint=filename_hint, model=model,
                    language=language, task=task, fp16=fp16, device=device,
                    progress_callback=progress_callback,
                )
            else:
                raise ValueError("audio_source must be str, Path, or bytes")
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _transcribe_chunks(
        self,
        audio_path: Path,
        chunks: List[Dict[str, float]],
        *,
        filename_hint: Optional[str],
        model: Optional[str],
        language: Optional[str],
        task: str,
        fp16: Optional[bool],
        device: Optional[str],
        progress_callback: Optional[Callable[[float, Optional[str]], None]],
    ) -> List[Dict[str, Any]]:
        """Transcribes each time-range chunk of ``audio_path`` and stitches results."""
        all_segments: List[Dict[str, Any]] = []
        total = len(chunks)
        source_bytes = audio_path.read_bytes()
        suffix = audio_path.suffix or ".wav"

        for idx, chunk in enumerate(chunks):
            self._emit_progress(
                progress_callback,
                idx / total,
                f"Transcribing chunk {idx + 1}/{total}...",
            )
            segment_bytes = self._extract_audio_range(
                audio_path, chunk["start"], chunk["end"],
                ffmpeg_bin=self._ffmpeg_bin,
            )
            if not segment_bytes:
                continue
            chunk_filename = f"chunk_{idx}{suffix}"
            try:
                result = self._post_transcribe_once(
                    segment_bytes,
                    filename_hint=chunk_filename,
                    model=model,
                    language=language,
                    task=task,
                    fp16=fp16,
                    device=device,
                )
            except Exception as exc:
                ASCIIColors.warning(
                    f"[whisper] Chunk {idx + 1}/{total} failed: {exc}. Skipping."
                )
                continue

            offset = float(chunk["start"])
            for seg in self._segments_from_result(result):
                seg = dict(seg)
                seg["start"] = float(seg.get("start", 0.0)) + offset
                seg["end"] = float(seg.get("end", 0.0)) + offset
                all_segments.append(seg)

        self._emit_progress(progress_callback, 1.0, "Done.")
        # Guard against unused-variable linters on source_bytes/suffix when
        # the loop short-circuits.
        _ = (source_bytes, suffix)
        return all_segments

    @staticmethod
    def _extract_audio_range(
        audio_path: Path, start_s: float, end_s: float, ffmpeg_bin: str = "ffmpeg"
    ) -> Optional[bytes]:
        """
        Extracts [start_s, end_s) from an audio file via ffmpeg, returning WAV
        bytes (16 kHz mono) or None on failure. WAV output keeps the server side
        simple (no compressed-format decoding differences across chunks).
        """
        duration = max(0.0, end_s - start_s)
        if duration <= 0:
            return None
        try:
            cmd = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-ss", f"{start_s:.3f}", "-t", f"{duration:.3f}",
                "-i", str(audio_path),
                "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=600)
            if result.returncode != 0 or not result.stdout:
                return None
            return result.stdout
        except Exception as exc:
            ASCIIColors.warning(f"[whisper] ffmpeg chunk extraction failed: {exc}")
            return None

    def transcribe_audio(
        self,
        audio_source: Union[str, Path, bytes],
        model: Optional[str] = None,
        progress_callback: Optional[Callable[[float, Optional[str]], None]] = None,
        timestamp: bool = False,
        time_granularity: str = _DEFAULT_TIME_GRANULARITY,
        **kwargs,
    ) -> str:
        """
        Transcribes audio into text.

        Args:
            audio_source: Path or raw bytes of the audio.
            model: Whisper model size (default: binding config).
            progress_callback: Optional ``fn(fraction: float, info: Optional[str])``
                invoked during chunked transcription of large files.
            timestamp: When True, prefix each line with its offset from file
                start as ``[HH:MM:SS] text``. When False (default), the whole
                transcript is collapsed into a single flowing paragraph.
            time_granularity: "seconds" (HH:MM:SS) or "milliseconds"
                (HH:MM:SS.mmm).
            **kwargs: language / task / fp16 / device / filename.

        Returns:
            The transcript formatted according to ``timestamp``.
        """
        # Ask the resource coordinator to make room before the daemon loads a
        # model: idle lower/equal-priority holders (e.g. a TTS voice) may be
        # reclaimed, but the critical LLM is never touched here.
        try:
            get_resource_manager().ensure_capacity("whisper")
        except Exception:
            pass
        self.ensure_server_is_running(wait=True)

        segments = self._transcribe_audio_segments(
            audio_source,
            model=model,
            language=kwargs.get("language"),
            task=kwargs.get("task", "transcribe"),
            fp16=kwargs.get("fp16"),
            device=kwargs.get("device"),
            filename=kwargs.get("filename"),
            progress_callback=progress_callback,
        )
        try:
            get_resource_manager().mark_used("whisper")
        except Exception:
            pass
        return compose_transcript(
            segments,
            timestamp=timestamp,
            granularity=time_granularity,
            diarize=False,
        )

    def transcribe_audio_with_diarization(
        self,
        audio_source: Union[str, Path, bytes],
        participants: Optional[List[str]] = None,
        voice_samples: Optional[Dict[str, Union[str, Path, bytes]]] = None,
        model: Optional[str] = None,
        progress_callback: Optional[Callable[[float, Optional[str]], None]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Transcribes audio with speaker diarization and voice matching.

        Segments speech, extracts acoustic embeddings using Whisper's audio encoder,
        and clusters them into distinct speakers. If voice_samples are provided,
        clusters are matched to reference voices. Unmatched clusters are mapped
        to participants in order of appearance, or 'Speaker 1', 'Speaker 2', etc.

        Args:
            progress_callback: Optional ``fn(fraction, info)`` for progress reporting.

        Returns:
            List[Dict[str, Any]]: List of dialogue turns with 'speaker', 'start', 'end', and 'text'.
        """
        # Reclaim idle spot from lower-priority modalities before loading a model.
        try:
            get_resource_manager().ensure_capacity("whisper")
        except Exception:
            pass
        self.ensure_server_is_running(wait=True)
        self._emit_progress(progress_callback, 0.0, "Loading audio for diarization...")

        if isinstance(audio_source, (str, Path)):
            audio_file = Path(audio_source)
            if not audio_file.exists():
                raise FileNotFoundError(f"Audio file not found at: {audio_source}")
            audio_bytes = audio_file.read_bytes()
            filename_hint = audio_file.name
        elif isinstance(audio_source, bytes):
            audio_bytes = audio_source
            filename_hint = kwargs.get("filename")
        else:
            raise ValueError("audio_source must be str, Path, or bytes")

        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

        # Encode reference voice samples to base64 if provided
        encoded_samples: Optional[Dict[str, str]] = None
        if voice_samples:
            encoded_samples = {}
            for spk_name, sample_src in voice_samples.items():
                if isinstance(sample_src, (str, Path)):
                    sp = Path(sample_src)
                    if sp.exists() and sp.is_file():
                        encoded_samples[spk_name] = base64.b64encode(sp.read_bytes()).decode('utf-8')
                elif isinstance(sample_src, bytes):
                    encoded_samples[spk_name] = base64.b64encode(sample_src).decode('utf-8')

        payload = {
            "audio_b64": audio_b64,
            "participants": participants,
            "voice_samples": encoded_samples,
            "model_name": model or self.config.get("model_name", "base"),
            "language": kwargs.get("language"),
            "task": kwargs.get("task", "transcribe"),
            "fp16": kwargs.get("fp16"),
            "device": kwargs.get("device"),
            "filename": filename_hint
        }

        response = self._post_json_request("/transcribe_diarize", data=payload)
        res_json = response.json()
        turns = res_json.get("turns", [])
        try:
            get_resource_manager().mark_used("whisper")
        except Exception:
            pass
        self._emit_progress(progress_callback, 1.0, "Done.")
        return turns

    # NOTE: transcribe_diarized_text() is provided concretely by the base
    # LollmsSTTBinding contract (calls transcribe_audio_with_diarization +
    # shared compose_transcript), so every STT binding renders diarized output
    # identically. Whisper inherits it — no local override needed.

    def shutdown_server(self) -> bool:
        """Sends an authenticated shutdown command to terminate the background server daemon."""
        if not self.is_server_running():
            return True
        try:
            resp = self._session.post(
                f"{self.base_url}/shutdown",
                headers=self._get_headers(),
                timeout=5
            )
            return resp.status_code == 200
        except Exception:
            return False

    def _write_pid_file(self, pid: int) -> None:
        try:
            self.pid_file.write_text(str(pid), encoding="utf-8")
        except Exception as e:
            ASCIIColors.warning(f"Could not write PID file {self.pid_file}: {e}")

    def _read_pid_file(self) -> Optional[int]:
        try:
            if self.pid_file.exists():
                return int(self.pid_file.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            pass
        return None

    def _delete_pid_file(self) -> None:
        try:
            self.pid_file.unlink(missing_ok=True)
        except Exception:
            pass

    def _is_our_server_process(self, pid: int) -> bool:
        """Verifies the PID belongs to our Whisper server before any kill attempt."""
        try:
            import psutil
            proc = psutil.Process(pid)
            cmdline = " ".join(proc.cmdline()).lower()
            return "whisper" in cmdline and "server" in cmdline and "main.py" in cmdline
        except ImportError:
            return True
        except Exception:
            return False

    def _terminate_pid(self, pid: int) -> bool:
        """Cross-platform process termination with escalation to force kill."""
        try:
            import psutil
            proc = psutil.Process(pid)
            proc.terminate()
            try:
                proc.wait(timeout=_FORCE_KILL_GRACE_S)
                return True
            except psutil.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=_FORCE_KILL_GRACE_S)
                return True
        except ImportError:
            pass
        except Exception:
            return False

        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(pid)],
                    capture_output=True, check=True
                )
            else:
                os.kill(pid, signal.SIGKILL)
            return True
        except Exception:
            return False

    def kill(self, force: bool = False) -> dict:
        """
        Terminates the Whisper server daemon.

        Graceful mode sends the authenticated HTTP /shutdown command and waits
        for the port to be released. Force mode (or an unresponsive daemon)
        escalates to OS-level process termination using the persisted PID file.

        Returns:
            dict: {"status": bool, "message": str}
        """
        was_running = self.is_server_running()
        pid = self._read_pid_file()

        if was_running and not force:
            if self.shutdown_server():
                start_time = time.time()
                while time.time() - start_time < _GRACEFUL_SHUTDOWN_TIMEOUT_S:
                    if not self.is_server_running():
                        self._delete_pid_file()
                        ASCIIColors.success("Whisper server shut down gracefully.")
                        return {"status": True, "message": "Whisper server shut down gracefully."}
                    time.sleep(0.3)
                ASCIIColors.warning("Graceful shutdown timed out. Escalating to force kill.")
            else:
                ASCIIColors.warning("HTTP shutdown failed. Escalating to force kill.")

        if pid is not None and self._is_our_server_process(pid):
            if self._terminate_pid(pid):
                self._delete_pid_file()
                ASCIIColors.success(f"Whisper server process (PID {pid}) terminated.")
                return {"status": True, "message": f"Whisper server process (PID {pid}) terminated."}
            ASCIIColors.error(f"Failed to terminate Whisper server process (PID {pid}).")
            return {"status": False, "message": f"Failed to terminate Whisper server process (PID {pid})."}

        if was_running:
            msg = (
                "Server is running but no valid PID file was found. "
                "Kill it manually or restart with a fresh cache directory."
            )
            ASCIIColors.error(msg)
            return {"status": False, "message": msg}

        self._delete_pid_file()
        return {"status": True, "message": "Whisper server was not running."}

    def restart(self) -> dict:
        """
        Force-kills the daemon and starts a fresh instance with current code.

        Returns:
            dict: {"status": bool, "message": str}
        """
        kill_result = self.kill(force=True)
        if not kill_result.get("status", False):
            return kill_result

        try:
            self.ensure_server_is_running(wait=True)
            if self.is_server_running():
                return {"status": True, "message": "Whisper server restarted and operational."}
            return {"status": False, "message": "Whisper server failed to become responsive after restart."}
        except Exception as e:
            trace_exception(e)
            return {"status": False, "message": f"Whisper server restart failed: {e}"}

    @staticmethod
    def _find_pids_listening_on_port(port: int) -> List[int]:
        """
        Best-effort discovery of every PID currently LISTENING on ``port``.

        Uses ``psutil.net_connections`` (cross-platform) and matches both the
        IPv4 and IPv6 loopback bindings. Returns an empty list when psutil is
        unavailable or the query fails, so callers degrade gracefully.
        """
        pids: set[int] = set()
        try:
            import psutil
        except ImportError:
            return []
        try:
            for conn in psutil.net_connections(kind="inet"):
                if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                    if conn.pid:
                        pids.add(int(conn.pid))
        except (psutil.AccessDenied, PermissionError):
            # System-wide socket enumeration needs elevation on some platforms;
            # fall back to the per-process view (only own processes).
            try:
                for proc in psutil.process_iter(["pid"]):
                    try:
                        for conn in proc.net_connections(kind="inet"):
                            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                                pids.add(int(proc.pid))
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        continue
            except Exception:
                return []
        except Exception:
            return []
        return sorted(pids)

    @staticmethod
    def _looks_like_whisper_server(pid: int) -> bool:
        """
        Heuristic: True when ``pid`` is (very likely) a Whisper STT daemon.

        Matches the server entrypoint script name and the ``whisper`` marker in
        the command line. Deliberately strict so we never kill an unrelated
        process that merely happens to bind the same port.
        """
        try:
            import psutil
        except ImportError:
            # Without psutil we cannot inspect the cmdline. Refuse to guess.
            return False
        try:
            cmdline = " ".join(psutil.Process(pid).cmdline()).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
            return False
        return ("whisper" in cmdline) and ("main.py" in cmdline or "server" in cmdline)

    def diagnose_port(self) -> dict:
        """Report which processes are monopolizing the daemon port.

        Returns a structured snapshot so an operator can decide whether the
        occupant is a friendly Whisper daemon (spawned by us, or a sibling
        instance) or an unrelated process squatting on the port. Each entry
        carries the PID, process name, command line, and whether it looks like
        a genuine Whisper server.

        Returns:
            dict: ``{"status": bool, "port": int, "pids": [...], "listeners": [...]}``
            where ``listeners`` is a list of per-process metadata dicts. Status
            is ``True`` when at least one listener was found.
        """
        port = int(getattr(self, "port", 0) or 0)
        listeners: List[dict] = []

        pids = self._find_pids_listening_on_port(port)
        for pid in pids:
            info = self._describe_process(pid)
            info["is_whisper"] = self._looks_like_whisper_server(pid)
            info["is_ours"] = self._is_our_server_process(pid)
            listeners.append(info)

        if not listeners:
            return {
                "status": False,
                "port": port,
                "pids": [],
                "listeners": [],
                "message": f"No process is listening on port {port}.",
            }

        friendly = sum(1 for entry in listeners if entry["is_whisper"])
        return {
            "status": True,
            "port": port,
            "pids": pids,
            "listeners": listeners,
            "message": (
                f"{len(listeners)} process(es) listening on port {port}; "
                f"{friendly} look(s) like a Whisper server."
            ),
        }

    @staticmethod
    def _describe_process(pid: int) -> dict:
        """Best-effort metadata snapshot for ``pid`` (never raises)."""
        entry = {"pid": int(pid), "name": None, "cmdline": None, "status": "unknown"}
        try:
            import psutil  # local import: optional dependency, degrade gracefully
        except Exception:
            return entry
        try:
            proc = psutil.Process(int(pid))
            entry["name"] = proc.name()
            try:
                entry["cmdline"] = proc.cmdline()
            except Exception:
                entry["cmdline"] = None
            entry["status"] = proc.status()
        except Exception:
            pass
        return entry

    def kill_port_owner(self, force: bool = False) -> dict:
        """Terminate any process listening on the daemon port.

        Unlike :meth:`kill`, this does NOT depend on our PID file: it finds
        whoever currently holds the port and terminates it. Whisper-like
        listeners are always terminated; unrelated processes are only
        terminated when ``force=True`` (guard against collateral damage).

        Args:
            force (bool): Also terminate non-Whisper processes holding the port.

        Returns:
            dict: ``{"status": bool, "message": str, "killed_pids": [...],
            "skipped_pids": [...]}``.
        """
        port = int(getattr(self, "port", 0) or 0)
        pids = self._find_pids_listening_on_port(port)

        if not pids:
            return {
                "status": True,
                "message": f"No process is listening on port {port}.",
                "killed_pids": [],
                "skipped_pids": [],
            }

        killed: List[int] = []
        skipped: List[int] = []
        for pid in pids:
            if not force and not self._looks_like_whisper_server(pid):
                skipped.append(pid)
                continue
            if self._terminate_pid(pid):
                killed.append(pid)

        parts = []
        if killed:
            parts.append(f"Terminated {len(killed)} process(es) on port {port}.")
            # Drop our own PID/token bookkeeping if we killed the port occupant.
            try:
                self._delete_pid_file()
            except Exception:
                pass
        if skipped:
            parts.append(
                f"Skipped {len(skipped)} non-Whisper process(es) (use force=True to kill)."
            )
        if not parts:
            parts.append(f"Failed to terminate the process(es) holding port {port}.")

        return {
            "status": bool(killed) or (not skipped),
            "message": " ".join(parts),
            "killed_pids": killed,
            "skipped_pids": skipped,
        }

    def reap(self, timeout_s: float = _FORCE_KILL_GRACE_S) -> dict:
        """
        Deterministically terminate ANY Whisper daemon on the configured port.

        Unlike :meth:`kill`, this does not rely on our own PID file (which is
        wrong when the daemon was spawned from a different ``cache_dir``, the
        classic stale-version trap). It:

          1. Tries a graceful HTTP ``/shutdown`` if the server answers.
          2. Force-kills the PID from our PID file (if it is our server).
          3. Force-kills **every** process still listening on the port that
             looks like a Whisper server.
          4. Waits until the port is released.

        Returns:
            dict: ``{"status": bool, "message": str, "killed_pids": List[int]}``
        """
        killed: List[int] = []

        # 1. Graceful attempt (only succeeds if the daemon shares our token).
        if self.is_server_running():
            try:
                self.shutdown_server()
            except Exception:
                pass
            deadline = time.time() + _GRACEFUL_SHUTDOWN_TIMEOUT_S
            while time.time() < deadline and self.is_server_running():
                time.sleep(0.2)

        # 2. Our own PID file (fast path, well-behaved daemon).
        own_pid = self._read_pid_file()
        if own_pid is not None and self._is_our_server_process(own_pid):
            if self._terminate_pid(own_pid):
                killed.append(own_pid)
            self._delete_pid_file()

        # 3. Port-owner sweep: catch orphans from a different cache_dir.
        for pid in self._find_pids_listening_on_port(self.port):
            if pid in killed or pid == os.getpid():
                continue
            if not self._looks_like_whisper_server(pid):
                ASCIIColors.warning(
                    f"[whisper] Port {self.port} held by PID {pid}, but it does "
                    "not look like a Whisper server; leaving it untouched."
                )
                continue
            if self._terminate_pid(pid) and pid not in killed:
                killed.append(pid)

        # 4. Wait for the port to be released.
        deadline = time.time() + max(0.0, float(timeout_s))
        while time.time() < deadline and self._find_pids_listening_on_port(self.port):
            time.sleep(0.2)

        still_held = self._find_pids_listening_on_port(self.port)
        if still_held:
            return {
                "status": False,
                "message": (
                    f"Port {self.port} is still held by PID(s) {sorted(still_held)} "
                    "after reaping. They may not look like Whisper servers."
                ),
                "killed_pids": killed,
            }
        return {
            "status": True,
            "message": (
                f"Port {self.port} freed; killed PID(s) {sorted(killed)}."
                if killed
                else f"Port {self.port} already free."
            ),
            "killed_pids": killed,
        }

    @staticmethod
    def list_models(**kwargs) -> List[str]:
        return ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3", "turbo"]

    def ps(self) -> List[dict]:
        """Return the server's model registry (``/ps``).

        Strictly returns the parsed JSON payload when it is a list. A non-list
        payload (a valid single-entry dict, a mocked return, or garbage) is
        wrapped in a one-element list so callers always get a ``List[dict]``
        **without** silently discarding a real entry. Connection failures
        surface as a single error dict — never an empty list, so callers can
        distinguish "server down" from "no models loaded".
        """
        try:
            resp = _module_get(
                f"{self.base_url}/ps",
                session=self._session,
                headers=self._get_headers(),
                timeout=10,
            )
            resp.raise_for_status()
            result = resp.json()
            if isinstance(result, list):
                return result
            if isinstance(result, dict):
                return [result]
            return [{"error": f"/ps returned unexpected type: {type(result).__name__}"}]
        except Exception as exc:
            return [{"error": f"Could not connect to server to get process status: {exc}"}]

    def status(self) -> dict:
        """
        Returns the daemon status and connection information.

        Returns:
            dict: {"status": bool, "message": str, "data": dict}
        """
        if not self.is_server_running():
            return {
                "status": False,
                "message": f"Whisper server is not running (expected at {self.base_url}).",
                "data": {
                    "running": False,
                    "base_url": self.base_url,
                    "health": None,
                    "resources": self._server_process_resources(),
                },
            }

        health = self._fetch_health() or {}
        resources = health.get("resources") or self._server_process_resources()
        model = health.get("model")
        device = health.get("device")
        loaded = health.get("models") or []
        device_desc = self._describe_device(device)

        if model is None and not loaded:
            state = "idle (no model loaded)"
        elif not loaded:
            state = f"model '{model}' loaded"
        else:
            state = (
                f"model '{model}' loaded; "
                f"{len(loaded)} resident: {', '.join(map(str, loaded))}"
            )

        usage = self._format_resource_usage(resources)
        summary = (
            f"Whisper server running on {self.base_url} | {state} | "
            f"device: {device_desc}"
        )
        if usage:
            summary += f" | {usage}"
        return {
            "status": True,
            "message": summary,
            "data": {
                "running": True,
                "base_url": self.base_url,
                "model": model,
                "device": device,
                "device_desc": device_desc,
                "models": loaded,
                "auth_required": health.get("auth_required"),
                "resources": resources,
                "health": health,
            },
        }

    def _fetch_health(self) -> Optional[dict]:
        """Return the server ``/health`` payload, or ``None`` if unreachable."""
        try:
            resp = _module_get(
                f"{self.base_url}/health",
                session=self._session,
                headers=self._get_headers(),
                timeout=5,
            )
            resp.raise_for_status()
            payload = resp.json()
            return payload if isinstance(payload, dict) else None
        except Exception:
            return None

    @staticmethod
    def _describe_device(device) -> str:
        """Human-readable compute-device label from the server's device string."""
        if not device:
            return "unknown (no model loaded)"
        text = str(device).lower()
        if text.startswith("cuda"):
            return f"GPU ({device})"
        if text.startswith("mps"):
            return f"GPU ({device}, Apple MPS)"
        if text == "cpu" or text.startswith("cpu"):
            return "CPU"
        return str(device)

    @staticmethod
    def _format_resource_usage(resources: dict) -> str:
        """Compact one-line summary of a resource snapshot (empty if none)."""
        if not isinstance(resources, dict):
            return ""
        parts = []
        if resources.get("rss_mb") is not None:
            parts.append(f"RAM {resources['rss_mb']} MB")
        if resources.get("vram_allocated_mb") is not None:
            parts.append(f"VRAM {resources['vram_allocated_mb']} MB allocated")
        if resources.get("vram_reserved_mb") is not None:
            parts.append(f"{resources['vram_reserved_mb']} MB reserved")
        gpu = resources.get("gpu")
        if isinstance(gpu, dict) and gpu.get("name"):
            parts.append(f"GPU '{gpu['name']}' ({gpu.get('total_mb')} MB total)")
        if resources.get("cpu_percent") is not None:
            parts.append(f"CPU {resources['cpu_percent']}%")
        if resources.get("threads") is not None:
            parts.append(f"{resources['threads']} threads")
        return "; ".join(parts)

    def _server_process_resources(self) -> dict:
        """Best-effort RAM/CPU footprint of the daemon process (never raises)."""
        info = {"pid": None, "rss_mb": None, "cpu_percent": None, "threads": None}
        pid = self._read_pid_file()
        if pid is None:
            pids = self._find_pids_listening_on_port(self.port)
            pid = pids[0] if pids else None
        if pid is None:
            return info
        info["pid"] = pid
        try:
            import psutil

            proc = psutil.Process(int(pid))
            info["rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
            info["cpu_percent"] = proc.cpu_percent(interval=0.0)
            info["threads"] = proc.num_threads()
        except Exception:
            pass
        return info


def _build_cli_binding(args: argparse.Namespace) -> WhisperSTTBinding:
    return WhisperSTTBinding(
        host=args.host,
        port=args.port,
        auto_start_server=False,
        wait_for_server=False,
        **({"cache_dir": args.cache_dir} if args.cache_dir else {}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="lollms-whisper",
        description="Management CLI for the shared Whisper STT daemon.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=9633, help="Server port")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override the models cache directory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="Show daemon status")
    subparsers.add_parser("ps", help="List loaded models and queue state")
    subparsers.add_parser("kill", help="Terminate the daemon (graceful, then force)")
    subparsers.add_parser("restart", help="Force-kill and relaunch the daemon")
    subparsers.add_parser("port", help="Diagnose and show the process listening on the daemon port")
    subparsers.add_parser("free-port", help="Kill whatever process is listening on the daemon port")

    args = parser.parse_args()

    binding = _build_cli_binding(args)

    if args.command == "status":
        result = binding.status()
        message = result.get("message")
        if message:
            print(message)
        print(json.dumps(result.get("data", result), indent=2))
        sys.exit(0 if result.get("status") else 1)
    elif args.command == "ps":
        print(json.dumps(binding.ps(), indent=2))
    elif args.command == "kill":
        result = binding.kill(force=False)
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("status") else 1)
    elif args.command == "restart":
        result = binding.restart()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("status") else 1)
    elif args.command == "port":
        result = binding.diagnose_port()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("status") else 1)
    elif args.command == "free-port":
        result = binding.kill_port_owner()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("status") else 1)


if __name__ == "__main__":
    main()