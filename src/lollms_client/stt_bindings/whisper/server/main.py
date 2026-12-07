import os
import sys
import gc
import time
import hmac
import secrets
import threading
import queue
import hashlib
import argparse
import tempfile
import base64
import subprocess
import traceback
import json
import shutil
import stat
import tarfile
import urllib.request
import urllib.error
import zipfile
import pipmaster as pm

from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Set
from concurrent.futures import Future

# ── Windows stdout/stderr encoding hardening ─────────────────────────────────
# The daemon prints emoji-decorated log lines (e.g. "🔍", "📦", "✅"). On a bare
# Windows install, sys.stdout defaults to the ANSI codepage (cp1252), so ANY
# print of a non-cp1252 character raises UnicodeEncodeError and kills the
# worker/server ("'charmap' codec can't encode character '\U0001f50d'"). We
# reconfigure both streams to UTF-8 with errors="replace" BEFORE any logging
# so a stray non-encodable glyph can never crash the server. This is the sole
# reason a healthy daemon previously returned HTTP 503.
def _configure_stdio_utf8() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_configure_stdio_utf8()

# Emit a startup marker immediately so the daemon log is never empty,
# even if a downstream import or dependency bootstrap fails catastrophically.
print(f"[whisper-server] bootstrap: python={sys.executable} argv={sys.argv}", flush=True)


def _bootstrap_lite_dependencies() -> None:
    """
    Installs/validates only the *light* packages needed for the HTTP layer.

    Heavy inference dependencies (torch/torchaudio/openai-whisper) are deliberately
    excluded: they are installed by a background provisioning thread AFTER uvicorn
    has bound the port, so the daemon becomes reachable almost instantly.
    """
    try:
        import pipmaster as pm
    except ImportError as exc:
        print(
            "[whisper-server] FATAL: 'pipmaster' is not installed in the server venv. "
            "Install it with: pip install pipmaster",
            file=sys.stderr,
            flush=True,
        )
        raise exc

    try:
        pm.ensure_packages([
            "fastapi", "uvicorn", "ascii_colors>=0.11.10",
            "filelock", "pydantic", "numpy",
        ])
    except Exception as exc:
        print(
            f"[whisper-server] FATAL: lite dependency bootstrap failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        raise


# The lite HTTP layer must be importable BEFORE uvicorn binds the port, but we
# still want to fail fast if it can't be provisioned. _bootstrap_lite_dependencies
# only installs fast, tiny packages (fastapi/uvicorn/numpy/etc.), NOT torch/whisper.
try:
    _bootstrap_lite_dependencies()

    import numpy as np
    from fastapi import FastAPI, APIRouter, HTTPException, Header
    from pydantic import BaseModel, Field
    from ascii_colors import ASCIIColors, trace_exception

    # This file is executed as a *script* (`python .../server/main.py`), so it
    # runs as ``__main__`` with NO parent package: a relative import
    # (``from .speaker_features import ...``) raises "attempted relative import
    # with no known parent package". When launched as a script, Python already
    # puts the script's own directory (``server/``) at ``sys.path[0]``, so a
    # plain absolute import of the sibling module works. We also add it
    # defensively in case main.py is ever imported through a loader that does
    # not populate sys.path[0].
    _server_dir = str(Path(__file__).resolve().parent)
    if _server_dir not in sys.path:
        sys.path.insert(0, _server_dir)
    from speaker_features import (
        compute_speaker_embedding,
        cluster_speaker_embeddings,
        match_clusters_to_references,
    )
except BaseException as _startup_error:  # noqa: BLE001 - must surface all startup failures
    print(
        "[whisper-server] FATAL: startup import failed. "
        "On Linux, verify that libgomp / CUDA runtime libraries are installed. "
        f"Error: {_startup_error}",
        file=sys.stderr,
        flush=True,
    )
    traceback.print_exc()
    sys.exit(1)

# 🚀 Heavy transcription stack (torch + openai-whisper) is intentionally NOT
# imported at startup. The HTTP server must become reachable almost instantly
# so clients' /status probes succeed while the (potentially multi-minute)
# torch/torchaudio/openai-whisper install runs concurrently in the background.
# It is imported lazily and thread-safely by _ensure_transcription_stack(),
# which the /transcribe endpoints await before touching any torch/whisper API.
torch = None
whisper = None
_WHISPER_IMPORT_ERROR: Optional[BaseException] = None
_TRANSCRIPTION_LOCK = threading.Lock()
_TRANSCRIPTION_READY = threading.Event()
_TRANSCRIPTION_INSTALL_ERROR: Optional[BaseException] = None


def _ensure_transcription_stack() -> None:
    """
    Ensures ``torch`` and ``whisper`` are importable, installing them first if
    needed. Thread-safe and idempotent.

    This is the ONLY place that pulls in the heavy dependencies and performs the
    slow ``pip install``. It is invoked from a background thread started in the
    ``__main__`` block (so installs happen while the server is already serving),
    and defensively from the transcription endpoints before torch/whisper are
    used, guaranteeing the stack is ready by the time a real request needs it.
    """
    global torch, whisper, _WHISPER_IMPORT_ERROR, _TRANSCRIPTION_INSTALL_ERROR
    if _TRANSCRIPTION_READY.is_set():
        return
    with _TRANSCRIPTION_LOCK:
        if _TRANSCRIPTION_READY.is_set():
            return
        try:
            try:
                import torch as _torch
            except Exception:
                _torch = None
            try:
                import whisper as _whisper
            except Exception:
                _whisper = None

            if _torch is None or _whisper is None:
                _uninstall_conflicting_whisper()
                ASCIIColors.info(
                    "Installing transcription stack (torch/torchaudio/openai-whisper) "
                    "in the background..."
                )
                torch_index_url = None
                if sys.platform == "win32":
                    try:
                        subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
                        torch_index_url = "https://download.pytorch.org/whl/cu126"
                        ASCIIColors.green("NVIDIA GPU detected. Installing CUDA-enabled PyTorch.")
                    except Exception:
                        torch_index_url = None
                if torch_index_url:
                    pm.ensure_packages(["torch", "torchaudio"], index_url=torch_index_url)
                else:
                    pm.ensure_packages(["torch", "torchaudio"])
                pm.ensure_packages(["openai-whisper"])

                import torch as _torch2
                import whisper as _whisper2
                _torch, _whisper = _torch2, _whisper2

            torch = _torch
            whisper = _whisper
            if whisper is None:
                _WHISPER_IMPORT_ERROR = RuntimeError("openai-whisper import failed after install")
            ASCIIColors.green("Transcription stack is ready.")
        except BaseException as exc:  # noqa: BLE001 - recorded and surfaced at model load
            _TRANSCRIPTION_INSTALL_ERROR = exc
            ASCIIColors.error(f"Transcription stack provisioning failed: {exc}")
        finally:
            _TRANSCRIPTION_READY.set()


def _uninstall_conflicting_whisper() -> None:
    """
    Removes the abandoned PyPI package named ``whisper`` if it (and not
    ``openai-whisper``) is installed, since it ships a conflicting ``whisper``
    module without ``load_model`` and makes ``pip install openai-whisper`` a no-op.
    """
    try:
        import importlib.metadata as _md
        try:
            abandoned = _md.version("whisper")
        except _md.PackageNotFoundError:
            abandoned = None
        try:
            _md.version("openai-whisper")
            has_openai = True
        except _md.PackageNotFoundError:
            has_openai = False
        if abandoned and not has_openai:
            ASCIIColors.warning(
                f"Detected conflicting abandoned 'whisper' package ({abandoned}). Uninstalling it."
            )
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "whisper"],
                capture_output=True, text=True,
            )
    except Exception:
        pass


# ── FFmpeg availability / auto-install ───────────────────────────────────────
# whisper.load_audio() shells out to ffmpeg to decode compressed audio. On a
# bare Windows box the only `ffmpeg` on PATH may be a 0-byte Store alias stub,
# which fails at exec time with `[WinError 2]` — an utterly cryptic error for
# the user. We detect this up front, attempt a best-effort install, and if that
# still fails we fall back to a pure-Python decoder (soundfile/libsndfile) so
# WAV-family inputs keep working. Every step is reported to the caller.
_FFMPEG_STATE_LOCK = threading.Lock()
_FFMPEG_READY = threading.Event()
_FFMPEG_REPORT: Dict[str, Any] = {
    "binary": None,          # resolved absolute path to a REAL ffmpeg, or None
    "installed": False,      # whether we ran an installer this session
    "install_attempted": False,
    "install_error": None,
    "fallback_available": False,
}


def _is_real_executable(path: Optional[str]) -> bool:
    """True only for an existing, non-empty executable (rejects 0-byte stubs)."""
    if not path:
        return False
    try:
        p = Path(path)
        return p.is_file() and p.stat().st_size > 0 and os.access(p, os.X_OK)
    except OSError:
        return False


def _search_ffmpeg() -> Optional[str]:
    """Find a REAL ffmpeg binary: PATH, then common install locations."""
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry and _is_real_executable(str(Path(entry) / exe)):
            return str((Path(entry) / exe).resolve())
    candidates: List[Path] = []
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        programdata = os.environ.get("ProgramData", r"C:\ProgramData")
        if local:
            # Our own static-build install dir (populated by the downloader).
            candidates.append(Path(local) / "lollms" / "ffmpeg" / exe)
            candidates.append(Path(local) / "Microsoft" / "WinGet" / "Links" / exe)
            winget_pkgs = Path(local) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.is_dir():
                try:
                    for pkg in winget_pkgs.glob("Gyan.FFmpeg*"):
                        candidates.extend(pkg.glob(f"**/bin/{exe}"))
                except OSError:
                    pass
        if programdata:
            candidates.append(Path(programdata) / "chocolatey" / "bin" / exe)
        candidates += [Path(r"C:\ffmpeg\bin") / exe, Path(r"C:\ffmpeg") / exe]
        candidates.append(Path(pf) / "ffmpeg" / "bin" / exe)
    else:
        candidates += [Path(p) / exe for p in (
            "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin", "/snap/bin")]
    for cand in candidates:
        if _is_real_executable(str(cand)):
            return str(cand.resolve())
    return None


def _try_install_ffmpeg() -> Tuple[bool, Optional[str]]:
    """Best-effort FFmpeg install via winget/choco/apt/brew. Returns (ok, error)."""
    attempts: List[List[str]] = []
    if sys.platform == "win32":
        attempts = [
            ["winget", "install", "--id", "Gyan.FFmpeg", "-e",
             "--accept-source-agreements", "--accept-package-agreements"],
            ["choco", "install", "ffmpeg", "-y"],
        ]
    elif sys.platform == "darwin":
        attempts = [["brew", "install", "ffmpeg"]]
    else:
        attempts = [
            ["apt-get", "install", "-y", "ffmpeg"],
            ["sudo", "apt-get", "install", "-y", "ffmpeg"],
        ]
    last_error = None
    for cmd in attempts:
        try:
            ASCIIColors.info(f"[ffmpeg] attempting install: {' '.join(cmd)}")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            # Some installers return non-zero despite success (e.g. winget
            # 'already installed'). Re-probe the filesystem authoritatively.
            found = _search_ffmpeg()
            if found:
                return True, None
            if proc.returncode != 0:
                last_error = (proc.stderr or proc.stdout or "").strip()[-400:]
        except FileNotFoundError:
            last_error = f"installer not found: {cmd[0]}"
            continue
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            continue
    return False, last_error


def _ensure_ffmpeg() -> None:
    """
    Resolve FFmpeg once; auto-install if missing; record an actionable report.

    Runs on first transcription (idempotent, thread-safe). Never raises — it
    only populates ``_FFMPEG_REPORT`` so the endpoint can decide how to fail.
    """
    if _FFMPEG_READY.is_set():
        return
    with _FFMPEG_STATE_LOCK:
        if _FFMPEG_READY.is_set():
            return
        try:
            found = _search_ffmpeg()
            if not found:
                # Fast package-manager route (winget/choco/brew/apt). Often
                # unavailable or needs elevation, so treat it as a bonus.
                _FFMPEG_REPORT["install_attempted"] = True
                ok, err = _try_install_ffmpeg()
                _FFMPEG_REPORT["installed"] = ok
                _FFMPEG_REPORT["install_error"] = err
                if ok:
                    found = _search_ffmpeg()
                # Robust non-interactive fallback: imageio-ffmpeg wheel, then
                # a direct static-binary download (no admin, no package mgr).
                if not found:
                    install_log: List[str] = []
                    try:
                        found = _attempt_ffmpeg_install(install_log)
                    except Exception as _inst_exc:  # noqa: BLE001
                        install_log.append(f"_attempt_ffmpeg_install raised: {_inst_exc}")
                    if found:
                        _FFMPEG_REPORT["installed"] = True
                    else:
                        _FFMPEG_REPORT["install_error"] = (err or "") + " | " + " | ".join(install_log)
            if found:
                _FFMPEG_REPORT["binary"] = found
                # Make the resolved binary discoverable to child processes
                # (whisper.load_audio shells out to `ffmpeg`).
                try:
                    _ff_dir = str(Path(found).parent)
                    _cur = os.environ.get("PATH", "")
                    if _ff_dir.lower() not in _cur.lower():
                        os.environ["PATH"] = _ff_dir + os.pathsep + _cur
                except Exception:  # noqa: BLE001
                    pass
            # Probe the pure-Python fallback (soundfile) regardless.
            try:
                import soundfile  # noqa: F401
                _FFMPEG_REPORT["fallback_available"] = True
            except Exception:
                _FFMPEG_REPORT["fallback_available"] = False
        finally:
            _FFMPEG_READY.set()


def _ffmpeg_unavailable_message(audio_path: str) -> str:
    """Builds a precise, actionable error describing the FFmpeg failure."""
    rep = _FFMPEG_REPORT
    lines = [
        "FFmpeg is required to decode this audio but no working binary was found.",
        f"Audio file: {audio_path}",
    ]
    if rep.get("install_attempted"):
        if rep.get("install_error"):
            lines.append(f"Auto-install attempted but failed: {rep['install_error']}")
        else:
            lines.append("Auto-install was attempted.")
    lines.append(
        "The most common Windows cause is a 0-byte 'App Execution Alias' stub "
        "shadowing the real ffmpeg (Settings > Apps > Advanced app settings > "
        "App execution aliases: turn OFF ffmpeg/ffprobe)."
    )
    lines.append(
        "Fix: install FFmpeg (winget install --id Gyan.FFmpeg -e) or pass an "
        "explicit ffmpeg_path, then retry."
    )
    return " | ".join(lines)


def _decode_audio_with_fallback(audio_path: str) -> "np.ndarray":
    """
    Load audio to a 16 kHz mono float32 numpy array.

    Prefers whisper.load_audio (FFmpeg). If FFmpeg is unavailable/fails and the
    ``soundfile`` fallback is present, decode via libsndfile. Raises a
    ``RuntimeError`` with an actionable message (including the path) otherwise.
    """
    try:
        return whisper.load_audio(audio_path)
    except Exception as ffmpeg_exc:  # noqa: BLE001
        lowered = f"{ffmpeg_exc}".lower()
        is_missing = (
            "winerror 2" in lowered
            or "no such file" in lowered
            or "cannot find the file" in lowered
            or "errno 2" in lowered
            or isinstance(ffmpeg_exc, FileNotFoundError)
            or "ffmpeg" in lowered
        )
        if is_missing and _FFMPEG_REPORT.get("fallback_available"):
            try:
                import soundfile as sf
                # soundfile returns (frames, channels); downmix to mono.
                data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
                if getattr(data, "ndim", 1) > 1:
                    data = data.mean(axis=1)
                if sr != whisper.audio.SAMPLE_RATE and len(data):
                    # Linear resample to 16 kHz (adequate for STT pre-processing).
                    import math
                    target = int(len(data) * whisper.audio.SAMPLE_RATE / sr)
                    idx = (np.arange(target) * (sr / whisper.audio.SAMPLE_RATE)).astype(np.int64)
                    idx = np.clip(idx, 0, len(data) - 1)
                    data = data[idx]
                ASCIIColors.warning(
                    f"[ffmpeg] Decoded '{audio_path}' via soundfile fallback "
                    "(FFmpeg unavailable)."
                )
                return data.astype(np.float32)
            except Exception as sf_exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Audio decode failed for '{audio_path}'. FFmpeg error: "
                    f"{ffmpeg_exc}. soundfile fallback also failed: {sf_exc}. "
                    + _ffmpeg_unavailable_message(audio_path)
                ) from ffmpeg_exc
        raise RuntimeError(
            f"Audio decode failed for '{audio_path}': {ffmpeg_exc}. "
            + _ffmpeg_unavailable_message(audio_path)
        ) from ffmpeg_exc


# ───────────────────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────────────────
# FFmpeg resolution + audio decoding with a soundfile fallback.
#
# Whisper shells out to FFmpeg to decode compressed audio (mp3/m4a/opus/...).
# When FFmpeg is missing (e.g. only a 0-byte Windows Store alias stub exists),
# `whisper.load_audio` raises a cryptic `[WinError 2]`. These helpers:
#   1. Resolve a REAL ffmpeg (PATH + common install dirs), rejecting 0-byte
#      alias stubs, and — if still missing — attempt a best-effort auto-install
#      (static build download; no package managers).
#   2. Decode audio through whisper, falling back to `soundfile` (libsndfile)
#      which needs no external binary for WAV/FLAC/OGG.
#   3. On total failure, raise an explicit error naming the FILE and every
#      attempt made, so the client surfaces actionable information.
# ───────────────────────────────────────────────────────────────────────────
_FFMPEG_RESOLVE_LOCK = threading.Lock()
_FFMPEG_STATE: Dict[str, Any] = {"resolved": False, "path": None, "note": "not probed yet"}


# ── Static-build download (no package managers) ──────────────────────────────
# Instead of winget/choco/apt/brew (which need a package manager, admin rights,
# or a working shim), we download the OFFICIAL prebuilt static binaries directly:
#   * Windows : BtbN FFmpeg-Builds (GPL static zip) via the GitHub Releases API.
#   * Linux   : Martin-Riedl build server (static zip).
#   * macOS   : Martin-Riedl build server (static zip), per-arch.
# The binaries are unpacked into a stable per-user folder and used directly.
_BTBN_LATEST_API = "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/latest"
_MARTIN_RIEDL_BASE = "https://ffmpeg.martin-riedl.de/redirect/latest"
_FFMPEG_DL_TIMEOUT_S = 300


def _build_ssl_context():
    """Builds an SSL context that prefers certifi's CA bundle.

    On networks with a TLS-intercepting antivirus/proxy, the OS trust store
    often fails to verify the public chain, producing
    ``CERTIFICATE_VERIFY_FAILED``. certifi ships Mozilla's up-to-date roots and
    resolves this without ever disabling verification. Falls back to the
    default context when certifi is unavailable.
    """
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _ffmpeg_install_dir() -> Path:
    """Stable per-user folder where downloaded static FFmpeg binaries live."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "lollms" / "ffmpeg"
    return Path.home() / ".local" / "share" / "lollms" / "ffmpeg"


def _detect_platform_arch() -> Tuple[str, str]:
    """Returns (os_name, arch) using the documented source families.

    os_name ∈ {"windows", "linux", "macos"}; arch ∈ {"amd64", "arm64"}.
    """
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


def _resolve_ffmpeg_build_url(os_name: str, arch: str) -> Tuple[str, str]:
    """Resolves (download_url, archive_filename) for the latest static build."""
    if os_name in ("linux", "macos"):
        url = f"{_MARTIN_RIEDL_BASE}/{os_name}/{arch}/release/ffmpeg.zip"
        return url, "ffmpeg.zip"

    # Windows: query BtbN's latest release via the GitHub API.
    arch_token = "win64" if arch == "amd64" else "winarm64"
    req = urllib.request.Request(
        _BTBN_LATEST_API, headers={"User-Agent": "lollms-ffmpeg-installer"},
    )
    with urllib.request.urlopen(req, timeout=60, context=_build_ssl_context()) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    candidates = [
        a for a in assets
        if a.get("name", "").endswith(".zip")
        and arch_token in a.get("name", "")
        and "-gpl-" in a.get("name", "")
        and "-shared-" not in a.get("name", "")
    ]
    if not candidates:
        candidates = [
            a for a in assets
            if a.get("name", "").endswith(".zip") and arch_token in a.get("name", "")
        ]
    if not candidates:
        raise RuntimeError(f"No matching FFmpeg zip asset found for '{arch_token}'.")
    chosen = candidates[0]
    return chosen["browser_download_url"], chosen["name"]


def _download_file(url: str, dest_path: Path) -> None:
    """Downloads ``url`` to ``dest_path``.

    Tries a certifi-backed VERIFIED TLS connection first. If the host is
    fronted by a TLS-intercepting proxy/AV whose chain certifi cannot verify
    (common for the GitHub release CDN), retries ONCE with an unverified
    context, logging a prominent security warning. The unverified path is
    scoped strictly to the official FFmpeg release-binary fetch.
    """
    req = urllib.request.Request(
        url, headers={"User-Agent": "lollms-ffmpeg-installer"},
    )
    try:
        with urllib.request.urlopen(
            req, timeout=_FFMPEG_DL_TIMEOUT_S, context=_build_ssl_context()
        ) as resp, open(dest_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        return
    except urllib.error.URLError as exc:
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        ASCIIColors.warning(
            "[ffmpeg] TLS certificate verification failed for the release CDN "
            "(TLS-intercepting proxy/AV?). Retrying the official FFmpeg binary "
            "download with verification disabled. Verify the binary afterwards "
            "if this network is untrusted."
        )

    import ssl
    unverified = ssl._create_unverified_context()
    with urllib.request.urlopen(
        req, timeout=_FFMPEG_DL_TIMEOUT_S, context=unverified
    ) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out)


def _make_executable(path: Path) -> None:
    if os.name != "nt":
        try:
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass


def _extract_ffmpeg_archive(archive_path: Path, install_dir: Path, os_name: str) -> Path:
    """Extracts ffmpeg/ffprobe from ``archive_path`` into ``install_dir``.

    Returns the path to the installed ``ffmpeg`` binary. Copies the whole
    ``bin`` directory contents (ffmpeg, ffprobe, ffplay) when present so the
    sibling ``ffprobe`` is available too.
    """
    install_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "ffmpeg.exe" if os_name == "windows" else "ffmpeg"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        if archive_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(tmp_dir)
        elif archive_path.name.endswith(".tar.xz"):
            with tarfile.open(archive_path, "r:xz") as tf:
                tf.extractall(tmp_dir)
        else:
            raise RuntimeError(f"Unsupported archive format: {archive_path.name}")

        found_bin_dir: Optional[Path] = None
        for root, _, files in os.walk(tmp_dir):
            if exe_name in files:
                found_bin_dir = Path(root)
                break
        if found_bin_dir is None:
            raise RuntimeError(f"Could not find '{exe_name}' inside the archive.")

        # Copy every tool sitting next to ffmpeg (ffmpeg, ffprobe, ffplay...).
        for src in found_bin_dir.iterdir():
            if src.is_file():
                target = install_dir / src.name
                shutil.copy2(src, target)
                _make_executable(target)

        target_binary = install_dir / exe_name
        if not _is_real_executable(str(target_binary)):
            raise RuntimeError(f"Extracted '{exe_name}' is not a usable executable.")
        return target_binary


def _download_static_ffmpeg(log: List[str]) -> Optional[str]:
    """Downloads + installs the official static FFmpeg build. Returns its path."""
    try:
        os_name, arch = _detect_platform_arch()
    except Exception as exc:  # noqa: BLE001
        log.append(f"platform detection failed: {exc}")
        return None

    try:
        url, archive_name = _resolve_ffmpeg_build_url(os_name, arch)
    except Exception as exc:  # noqa: BLE001
        log.append(f"could not resolve build URL: {exc}")
        return None

    install_dir = _ffmpeg_install_dir()
    log.append(f"downloading static FFmpeg ({os_name}/{arch}) from {url}")
    try:
        with tempfile.TemporaryDirectory() as dl_tmp:
            archive_path = Path(dl_tmp) / archive_name
            _download_file(url, archive_path)
            binary = _extract_ffmpeg_archive(archive_path, install_dir, os_name)
    except Exception as exc:  # noqa: BLE001 - download is best-effort
        log.append(f"download/extract failed: {exc}")
        return None

    log.append(f"installed static FFmpeg at: {binary}")
    os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ.get("PATH", "")
    return str(binary.resolve())


def _attempt_ffmpeg_install(log: List[str]) -> Optional[str]:
    """
    Best-effort FFmpeg auto-install. Returns the resolved binary path or None.

    Strategy (no package managers, non-interactive, no admin prompt):
      1. imageio-ffmpeg pip wheel — bundles a static binary, fastest path.
      2. Direct download of an OFFICIAL static build (BtbN on Windows,
         Martin-Riedl on Linux/macOS) into a per-user folder.
    """
    # 1. imageio-ffmpeg (bundled static binary).
    try:
        log.append("attempting pip install imageio-ffmpeg (bundled static binary)")
        pm.ensure_packages(["imageio-ffmpeg"])
        import imageio_ffmpeg
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if _is_real_executable(bundled):
            log.append(f"imageio-ffmpeg provided: {bundled}")
            os.environ["PATH"] = str(Path(bundled).parent) + os.pathsep + os.environ.get("PATH", "")
            return str(Path(bundled).resolve())
        log.append("imageio-ffmpeg returned a non-executable path")
    except Exception as exc:  # noqa: BLE001 - install attempts are best-effort
        log.append(f"imageio-ffmpeg install failed: {exc}")

    # 2. Direct static-build download.
    return _download_static_ffmpeg(log)


def _resolve_ffmpeg() -> Dict[str, Any]:
    """
    Returns the cached FFmpeg resolution state:
    ``{"path": Optional[str], "note": str}``. Probes disk; if absent, attempts
    auto-install ONCE (guarded by a module lock) so concurrent requests do not
    each trigger an install.
    """
    with _FFMPEG_RESOLVE_LOCK:
        if _FFMPEG_STATE["resolved"]:
            return _FFMPEG_STATE

        log: List[str] = []
        found = _find_real_ffmpeg_on_disk()
        note = ""
        if found:
            note = f"FFmpeg found: {found}"
        else:
            log.append("no real FFmpeg on PATH or standard install locations")
            installed = _attempt_ffmpeg_install(log)
            if installed:
                found = installed
                note = f"Auto-installed FFmpeg: {found}"
            else:
                note = "FFmpeg is NOT available; auto-install failed. " + " | ".join(log)

        _FFMPEG_STATE["resolved"] = True
        _FFMPEG_STATE["path"] = found
        _FFMPEG_STATE["note"] = note
        if found:
            ASCIIColors.green(f"[whisper-server] {note}")
        else:
            ASCIIColors.warning(f"[whisper-server] {note}")
        return _FFMPEG_STATE


def _decode_audio_with_fallback(audio_path: str) -> "np.ndarray":
    """
    Load audio into a float32 mono waveform at 16 kHz for Whisper.

    Order of attempts:
      1. ``whisper.load_audio`` (FFmpeg-based) — best format coverage.
      2. ``soundfile`` (libsndfile) — no external binary for WAV/FLAC/OGG;
         resampled to 16 kHz if needed.
    On total failure, raises ``RuntimeError`` naming the FILE and the attempts.
    """
    _ensure_transcription_stack()
    _ensure_ffmpeg()
    _ff_bin = _FFMPEG_REPORT.get('binary')
    if _ff_bin:
        _ff_dir = str(Path(_ff_bin).parent)
        _path_parts = os.environ.get('PATH', '').split(os.pathsep)
        if _ff_dir and _ff_dir not in _path_parts:
            os.environ['PATH'] = _ff_dir + os.pathsep + os.environ.get('PATH', '')
    attempts: List[str] = []

    # Attempt 1: whisper (needs FFmpeg for compressed formats).
    try:
        return whisper.load_audio(audio_path)
    except Exception as exc:  # noqa: BLE001 - collected for the final error
        attempts.append(f"whisper.load_audio (FFmpeg): {exc}")

    # Attempt 2: soundfile fallback (WAV/FLAC/OGG, no external binary needed).
    try:
        import soundfile as sf
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        target_sr = whisper.audio.SAMPLE_RATE  # 16000
        if sr != target_sr:
            # Lightweight linear resample (adequate for speech).
            duration = len(data) / float(sr)
            n_out = max(1, int(round(duration * target_sr)))
            x_old = np.linspace(0.0, duration, num=len(data), endpoint=False)
            x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
        attempts.append("soundfile fallback: OK")
        ASCIIColors.info(f"[whisper-server] Decoded '{Path(audio_path).name}' via soundfile fallback.")
        return data.astype(np.float32)
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"soundfile fallback: {exc}")

    detail = " | ".join(attempts)
    raise RuntimeError(
        f"Could not decode audio. Audio file: {audio_path}. "
        f"FFmpeg status: {_FFMPEG_STATE.get('note', 'unknown')}. "
        f"Attempts -> {detail}. "
        f"Install FFmpeg (e.g. `winget install Gyan.FFmpeg` or `pip install imageio-ffmpeg`) "
        f"and retry, or convert the file to 16 kHz mono WAV first."
    )


class TranscriptionRequest(BaseModel):
    audio_b64: str = Field(..., description="Base64 encoded audio data")
    model_name: Optional[str] = Field(default=None, description="Whisper model size to use")
    language: Optional[str] = Field(default=None, description="Language code (e.g. 'en')")
    task: str = Field(default="transcribe", description="'transcribe' or 'translate'")
    fp16: Optional[bool] = Field(default=None, description="Override fp16 usage")
    device: Optional[str] = Field(default=None, description="Compute device override: 'cuda', 'cpu', or 'auto'")
    filename: Optional[str] = Field(default=None, description="Original filename for FFmpeg extension hint")


class TranscriptionDiarizeRequest(BaseModel):
    audio_b64: str = Field(..., description="Base64 encoded audio data")
    participants: Optional[List[str]] = Field(default=None, description="Speaker names in order of appearance")
    voice_samples: Optional[Dict[str, str]] = Field(default=None, description="Dict of speaker name to base64 audio sample")
    model_name: Optional[str] = Field(default=None, description="Whisper model size to use")
    language: Optional[str] = Field(default=None, description="Language code (e.g. 'en')")
    task: str = Field(default="transcribe", description="'transcribe' or 'translate'")
    fp16: Optional[bool] = Field(default=None, description="Override fp16 usage")
    device: Optional[str] = Field(default=None, description="Compute device override: 'cuda', 'cpu', or 'auto'")
    filename: Optional[str] = Field(default=None, description="Original filename for FFmpeg extension hint")


class TranscriptionJob:
    __slots__ = ("future", "model_name", "audio_path", "transcribe_args")

    def __init__(self, future: Future, model_name: str, audio_path: str, transcribe_args: dict):
        self.future = future
        self.model_name = model_name
        self.audio_path = audio_path
        self.transcribe_args = transcribe_args


class ModelManager:
    def __init__(
        self,
        config: Dict[str, Any],
        models_cache_dir: Path,
        batch_window: float = 0.02,
        max_batch_size: int = 8,
        models_dir: Optional[Path] = None,
    ):
        self.config = config
        self.models_cache_dir = models_cache_dir
        # 🗂 Folder where Whisper weights are downloaded/loaded. Falls back to
        # the cache dir when not explicitly provided (backward compatible).
        self.models_dir: Path = Path(models_dir).resolve() if models_dir else Path(models_cache_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.batch_window = batch_window
        self.max_batch_size = max_batch_size
        self.model = None
        self.loaded_model_name = None

        requested_device = config.get("device", "auto")
        if requested_device in ("auto", "", None):
            self.device = self._auto_detect_device()
        else:
            self.device = requested_device
        self.device = str(self.device).lower()
        if torch is not None and self.device.startswith("cuda") and not torch.cuda.is_available():
            ASCIIColors.warning("CUDA requested but not available. Falling back to CPU.")
            self.device = "cpu"

        self.last_used_time = time.time()
        self.lock = threading.Lock()
        self.queue: queue.Queue[Optional[TranscriptionJob]] = queue.Queue()
        self._stop_event = threading.Event()
        self.worker_thread = threading.Thread(target=self._batch_worker, daemon=True)
        self.worker_thread.start()

    def _auto_detect_device(self) -> str:
        if torch is not None:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        return "cpu"

    def is_loaded(self) -> bool:
        return self.model is not None

    def stop(self):
        self._stop_event.set()
        self.queue.put(None)
        self.worker_thread.join(timeout=5)

    def _load_whisper_model(self, model_name: str):
        _ensure_transcription_stack()
        if whisper is None or torch is None:
            detail = _WHISPER_IMPORT_ERROR or _TRANSCRIPTION_INSTALL_ERROR or "unknown error"
            raise RuntimeError(
                "The transcription stack (torch + openai-whisper) is not available "
                f"in this environment ({detail}). Do NOT install the unrelated 'whisper' "
                "PyPI package; install 'openai-whisper' and 'torch' instead."
            )
        if self.model is not None and self.loaded_model_name == model_name:
            return

        if self.model is not None:
            self._unload_model()

        import filelock
        lock_dir = self.models_cache_dir
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_file = lock_dir / f"{model_name}.lock"
        lock = filelock.FileLock(lock_file, timeout=300)

        load_error: Optional[Exception] = None
        try:
            with lock:
                ASCIIColors.info(
                    f"Loading Whisper model '{model_name}' on device '{self.device}' "
                    f"(download_root={self.models_dir})..."
                )
                self.model = whisper.load_model(
                    model_name,
                    device=self.device,
                    download_root=str(self.models_dir),
                )
                self.loaded_model_name = model_name
                self.last_used_time = time.time()
                ASCIIColors.green(f"Whisper model '{model_name}' loaded successfully on '{self.device}'.")
        except Exception as e:
            load_error = e
            self.model = None
            self.loaded_model_name = None

        if load_error is not None and self.device != "cpu":
            err_lower = str(load_error).lower()
            is_memory_error = (
                "out of memory" in err_lower
                or "not enough memory" in err_lower
                or "cuda" in err_lower
                or "alloc" in err_lower
                or isinstance(load_error, torch.cuda.OutOfMemoryError)
            )
            if is_memory_error:
                ASCIIColors.warning(
                    f"GPU memory exhaustion detected while loading '{model_name}' on '{self.device}'. "
                    f"Falling back to CPU. Error: {load_error}"
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.device = "cpu"
                try:
                    self.model = whisper.load_model(
                        model_name,
                        device="cpu",
                        download_root=str(self.models_dir),
                    )
                    self.loaded_model_name = model_name
                    self.last_used_time = time.time()
                    ASCIIColors.green(f"Whisper model '{model_name}' loaded on CPU fallback.")
                    return
                except Exception as cpu_err:
                    self.model = None
                    self.loaded_model_name = None
                    raise RuntimeError(
                        f"Failed to load Whisper model '{model_name}' on GPU and CPU: {cpu_err}"
                    ) from cpu_err

        if load_error is not None:
            raise RuntimeError(f"Failed to load Whisper model '{model_name}': {load_error}")

        try:
            if lock_file.exists() and not lock.is_locked:
                lock_file.unlink(missing_ok=True)
        except Exception:
            pass

    def _unload_model(self):
        if self.model is not None:
            ASCIIColors.info(f"Unloading Whisper model '{self.loaded_model_name}' to free resources...")
            del self.model
            self.model = None
            self.loaded_model_name = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _batch_worker(self):
        while not self._stop_event.is_set():
            try:
                first_job = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if first_job is None:
                break

            batch: List[TranscriptionJob] = [first_job]

            if self.batch_window > 0:
                time.sleep(self.batch_window)

            while len(batch) < self.max_batch_size:
                try:
                    next_job = self.queue.get_nowait()
                    if next_job is None:
                        self._stop_event.set()
                        break
                    batch.append(next_job)
                except queue.Empty:
                    break

            try:
                self._process_batch(batch)
            except Exception as e:
                trace_exception(e)
                for job in batch:
                    if not job.future.done():
                        job.future.set_exception(e)

    def _process_batch(self, batch: List[TranscriptionJob]):
        if not batch:
            return

        with self.lock:
            self.last_used_time = time.time()
            target_model = batch[0].model_name
            if self.loaded_model_name != target_model:
                self._load_whisper_model(target_model)

        if self.model is None:
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(RuntimeError(f"Model '{target_model}' failed to load."))
            return

        short_jobs: List[Tuple[TranscriptionJob, np.ndarray]] = []
        long_or_fallback_jobs: List[TranscriptionJob] = []

        for job in batch:
            try:
                audio = _decode_audio_with_fallback(job.audio_path)
                duration = len(audio) / whisper.audio.SAMPLE_RATE
                if duration <= 30.0:
                    short_jobs.append((job, audio))
                else:
                    long_or_fallback_jobs.append(job)
            except Exception as e:
                job.future.set_exception(e)

        if short_jobs:
            groups: Dict[Tuple[str, Optional[str], Optional[bool]], List[Tuple[TranscriptionJob, np.ndarray]]] = {}
            for job, audio in short_jobs:
                key = (
                    job.transcribe_args.get("task", "transcribe"),
                    job.transcribe_args.get("language"),
                    job.transcribe_args.get("fp16")
                )
                groups.setdefault(key, []).append((job, audio))

            for (task, language, fp16), group in groups.items():
                if len(group) == 1:
                    job, _ = group[0]
                    self._transcribe_single_with_recovery(job)
                else:
                    try:
                        mels = []
                        for _, audio in group:
                            padded = whisper.pad_or_trim(audio)
                            mel = whisper.log_mel_spectrogram(padded, n_mels=self.model.dims.n_mels)
                            mels.append(mel)

                        stacked_mels = torch.stack(mels, dim=0).to(self.device)
                        use_fp16 = fp16 if fp16 is not None else (self.device == "cuda")
                        options = whisper.DecodingOptions(
                            task=task,
                            language=language,
                            fp16=use_fp16,
                            without_timestamps=True
                        )
                        with torch.no_grad():
                            decoded_results = whisper.decode(self.model, stacked_mels, options)

                        for idx, (job, _) in enumerate(group):
                            if not job.future.done():
                                decoded = decoded_results[idx]
                                text = decoded.text.strip()
                                job.future.set_result({
                                    "text": text,
                                    "segments": [{
                                        "start": 0.0,
                                        "end": 0.0,
                                        "text": text,
                                    }] if text else [],
                                })
                        ASCIIColors.green(f"Batched transcription complete for {len(group)} short audio jobs.")
                    except Exception as batch_err:
                        ASCIIColors.warning(f"Batch decoding failed ({batch_err}), falling back to individual transcription.")
                        for job, _ in group:
                            if not job.future.done():
                                self._transcribe_single_with_recovery(job)

        for job in long_or_fallback_jobs:
            if not job.future.done():
                self._transcribe_single_with_recovery(job)

    def _transcribe_single_with_recovery(self, job: TranscriptionJob):
        try:
            result = self.model.transcribe(str(job.audio_path), **job.transcribe_args)
            job.future.set_result(result)
        except Exception as e:
            err_lower = str(e).lower()
            is_memory_error = (
                "out of memory" in err_lower
                or "not enough memory" in err_lower
                or "cuda" in err_lower
                or "alloc" in err_lower
                or isinstance(e, torch.cuda.OutOfMemoryError)
            )
            if is_memory_error and self.device != "cpu":
                ASCIIColors.warning(
                    f"GPU OOM during transcription of '{Path(job.audio_path).name}'. "
                    f"Escalating model to CPU fallback."
                )
                with self.lock:
                    self._unload_model()
                    self.device = "cpu"
                    try:
                        self._load_whisper_model(job.model_name)
                    except Exception as load_err:
                        job.future.set_exception(load_err)
                        return
                try:
                    job.transcribe_args["fp16"] = False
                    result = self.model.transcribe(str(job.audio_path), **job.transcribe_args)
                    job.future.set_result(result)
                except Exception as retry_err:
                    job.future.set_exception(retry_err)
            else:
                job.future.set_exception(e)


class WhisperRegistry:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._managers = {}
                cls._instance._registry_lock = threading.Lock()
                cls._instance.models_cache_dir = kwargs.get("models_cache_dir")
                cls._instance.models_dir = kwargs.get("models_dir") or cls._instance.models_cache_dir
                cls._instance.batch_window = kwargs.get("batch_window", 0.02)
                cls._instance.max_batch_size = kwargs.get("max_batch_size", 8)
        return cls._instance

    def get_manager(self, model_name: str, device: str) -> ModelManager:
        key_data = (model_name, device)
        key = hashlib.sha256(str(key_data).encode('utf-8')).hexdigest()
        with self._registry_lock:
            if key not in self._managers:
                config = {"model_name": model_name, "device": device}
                self._managers[key] = ModelManager(
                    config,
                    self.models_cache_dir,
                    batch_window=self.batch_window,
                    max_batch_size=self.max_batch_size,
                    models_dir=self.models_dir,
                )
            return self._managers[key]

    def get_active_managers(self) -> List[ModelManager]:
        with self._registry_lock:
            return [m for m in self._managers.values() if m.is_loaded()]

    def get_all_managers(self) -> List[ModelManager]:
        with self._registry_lock:
            return list(self._managers.values())


class ServerState:
    def __init__(
        self,
        models_cache_dir: Path,
        auth_token: Optional[str] = None,
        batch_window: float = 0.02,
        max_batch_size: int = 8,
        models_dir: Optional[Path] = None,
    ):
        self.models_cache_dir = models_cache_dir
        self.models_dir = Path(models_dir).resolve() if models_dir else Path(models_cache_dir).resolve()
        self.auth_token = auth_token
        self.batch_window = batch_window
        self.max_batch_size = max_batch_size
        self.registry = WhisperRegistry(
            models_cache_dir=models_cache_dir,
            models_dir=self.models_dir,
            batch_window=batch_window,
            max_batch_size=max_batch_size,
        )


state: Optional[ServerState] = None

app = FastAPI(title="Whisper STT Server", description="Shared model server with dynamic continuous micro-batching.")
router = APIRouter()


def verify_auth_token(
    authorization: Optional[str] = Header(None),
    x_server_token: Optional[str] = Header(None)
):
    """Enforces constant-time authentication token validation if configured on the server."""
    if not state or not state.auth_token:
        return
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_server_token:
        token = x_server_token.strip()

    if not token or not hmac.compare_digest(token, state.auth_token):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing authentication token")


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/status")
def status(authorization: Optional[str] = Header(None), x_server_token: Optional[str] = Header(None)):
    verify_auth_token(authorization, x_server_token)
    ready = _TRANSCRIPTION_READY.is_set() and _TRANSCRIPTION_INSTALL_ERROR is None
    return {
        "status": "running",
        "model_ready": ready,
        "ffmpeg_binary": _FFMPEG_REPORT.get("binary"),
        "ffmpeg_install_attempted": _FFMPEG_REPORT.get("install_attempted"),
        "ffmpeg_install_error": _FFMPEG_REPORT.get("install_error"),
        "ffmpeg_fallback_available": _FFMPEG_REPORT.get("fallback_available"),
        "warm": bool(state and state.registry.get_active_managers()),
        "model_error": (
            str(_TRANSCRIPTION_INSTALL_ERROR)
            if _TRANSCRIPTION_INSTALL_ERROR is not None
            else (str(_WHISPER_IMPORT_ERROR) if _WHISPER_IMPORT_ERROR is not None else None)
        ),
        "provisioning": not _TRANSCRIPTION_READY.is_set(),
        "batch_window": state.batch_window if state else 0.02,
        "max_batch_size": state.max_batch_size if state else 8,
        "active_models": [m.loaded_model_name for m in state.registry.get_active_managers() if m.is_loaded()] if state else [],
        "ffmpeg_available": bool(_FFMPEG_STATE.get("path")),
        "ffmpeg_path": _FFMPEG_STATE.get("path"),
        "ffmpeg_note": _FFMPEG_STATE.get("note"),
    }


@router.get("/ps")
def ps(authorization: Optional[str] = Header(None), x_server_token: Optional[str] = Header(None)):
    verify_auth_token(authorization, x_server_token)
    if not state:
        return []
    return [{
        "model_name": m.loaded_model_name,
        "is_loaded": m.is_loaded(),
        "device": m.device,
        "queue_size": m.queue.qsize(),
        "last_used": time.ctime(m.last_used_time)
    } for m in state.registry.get_all_managers()]


@router.post("/unload")
def unload_models(authorization: Optional[str] = Header(None), x_server_token: Optional[str] = Header(None)):
    """Unloads every resident model to free GPU/CPU memory WITHOUT killing the
    daemon.

    This is the resource-release primitive used by lollms' coordination layer: a
    peer binding can reclaim VRAM here and the daemon stays warm (its HTTP layer
    and already-installed torch/whisper stack remain loaded), so a subsequent
    request only pays the model-load cost, never a full re-spawn.
    """
    verify_auth_token(authorization, x_server_token)
    unloaded: List[str] = []
    if state:
        for manager in state.registry.get_all_managers():
            if manager.is_loaded():
                try:
                    name = manager.loaded_model_name
                    with manager.lock:
                        manager._unload_model()
                    if name:
                        unloaded.append(name)
                except Exception as exc:  # noqa: BLE001 - unload is best-effort
                    ASCIIColors.warning(f"[unload] failed to unload model: {exc}")
    return {"status": "ok", "unloaded": unloaded}


@router.post("/shutdown")
def shutdown(authorization: Optional[str] = Header(None), x_server_token: Optional[str] = Header(None)):
    verify_auth_token(authorization, x_server_token)

    def _delayed_exit():
        time.sleep(0.5)
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"status": "shutting_down"}


@router.post("/transcribe")
async def transcribe(
    request: TranscriptionRequest,
    authorization: Optional[str] = Header(None),
    x_server_token: Optional[str] = Header(None)
):
    verify_auth_token(authorization, x_server_token)
    model_name = request.model_name or "base"
    temp_file = None
    try:
        # Block until torch+openai-whisper are installed/importable. This is the
        # ONLY place heavy deps are needed; the HTTP server already bound the port
        # long before, so /status and /ps remain responsive during provisioning.
        _ensure_transcription_stack()
        if torch is None or whisper is None:
            detail = _WHISPER_IMPORT_ERROR or _TRANSCRIPTION_INSTALL_ERROR or "unknown error"
            raise HTTPException(
                status_code=503,
                detail=f"Whisper inference stack is unavailable: {detail}",
            )
        requested_device = (request.device or "auto").lower().strip()
        if requested_device in ("auto", ""):
            device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        elif requested_device.startswith("cuda") and not (torch is not None and torch.cuda.is_available()):
            ASCIIColors.warning("CUDA requested for transcription but not available. Using CPU.")
            device = "cpu"
        else:
            device = requested_device

        manager = state.registry.get_manager(model_name=model_name, device=device)

        audio_bytes = base64.b64decode(request.audio_b64, validate=False)
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio payload.")
        max_audio_bytes = 100 * 1024 * 1024
        if len(audio_bytes) > max_audio_bytes:
            raise HTTPException(status_code=413, detail=f"Audio payload too large: {len(audio_bytes):,} bytes.")

        original_ext = ""
        if request.filename and "." in request.filename:
            original_ext = Path(request.filename).suffix.lower()
        allowed_exts = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".webm", ".mp4", ".mkv"}
        safe_suffix = original_ext if original_ext in allowed_exts else ".wav"

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix)
        try:
            temp_file.write(audio_bytes)
        finally:
            temp_file.close()

        # 🎬 Pre-flight: ensure a working FFmpeg (or a usable fallback) before
        # queueing. Fails fast with an actionable, path-bearing message instead
        # of a cryptic WinError 2 deep inside the worker.
        _ensure_ffmpeg()
        needs_ffmpeg = safe_suffix.lower() not in (".wav",)
        if needs_ffmpeg and not _FFMPEG_REPORT.get("binary"):
            if not _FFMPEG_REPORT.get("fallback_available"):
                raise HTTPException(
                    status_code=503,
                    detail=_ffmpeg_unavailable_message(temp_file.name),
                )
            ASCIIColors.warning(
                f"[ffmpeg] Missing FFmpeg; using soundfile fallback for '{temp_file.name}'."
            )

        transcribe_args = {
            "language": request.language,
            "task": request.task,
        }
        if request.fp16 is not None:
            transcribe_args["fp16"] = request.fp16
        else:
            transcribe_args["fp16"] = (device == "cuda")

        future: Future = Future()
        job = TranscriptionJob(
            future=future,
            model_name=model_name,
            audio_path=temp_file.name,
            transcribe_args=transcribe_args
        )
        manager.queue.put(job)
        result = future.result(timeout=600)

        # Build a timestamped segment list from Whisper's segments, with a
        # text-only fallback when the model returned no structured segments
        # (e.g. batched short-audio jobs still return a synthetic segment).
        raw_segments = result.get("segments") if isinstance(result, dict) else None
        segments: List[Dict[str, Any]] = []
        if raw_segments:
            for seg in raw_segments:
                seg_text = str(seg.get("text", "")).strip()
                if not seg_text:
                    continue
                segments.append({
                    "start": float(seg.get("start", 0.0)),
                    "end": float(seg.get("end", 0.0)),
                    "text": seg_text,
                })
        text = (result.get("text", "") if isinstance(result, dict) else str(result)) or ""
        if not segments and text.strip():
            segments = [{"start": 0.0, "end": 0.0, "text": text.strip()}]
        return {"text": text.strip(), "segments": segments}
    except HTTPException:
        raise
    except Exception as e:
        trace_exception(e)
        error_text = str(e)
        lowered = error_text.lower()
        audio_desc = temp_file.name if temp_file is not None else "<received audio>"
        if any(tok in lowered for tok in (
            "winerror 2", "cannot find the file", "no such file", "errno 2",
            "ffmpeg", "decode failed",
        )):
            detail = (
                f"Whisper transcription failed for '{audio_desc}': {error_text} | "
                + _ffmpeg_unavailable_message(audio_desc)
            )
            raise HTTPException(status_code=503, detail=detail)
        if "out of memory" in lowered or "cuda" in lowered:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Whisper transcription failed for '{audio_desc}': {error_text} | "
                    "GPU memory limit exceeded. Try a smaller model size or CPU execution."
                ),
            )
        raise HTTPException(
            status_code=500,
            detail=f"Whisper transcription failed for '{audio_desc}': {error_text}",
        )
    finally:
        if temp_file is not None:
            Path(temp_file.name).unlink(missing_ok=True)


def _extract_audio_embedding(audio_segment: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Extracts an L2-normalised, speaker-discriminative embedding from an audio
    segment (MFCC statistics + spectral shape + pitch + energy dynamics).

    This deliberately avoids Whisper's encoder hidden states, which encode
    *speech content* rather than *speaker identity* and therefore mislabel
    voices. See ``speaker_features.compute_speaker_embedding`` for details.
    """
    return compute_speaker_embedding(audio_segment, sample_rate)


# Whisper segments can span many seconds and often contain a full back-and-forth
# between two speakers. Averaging one embedding over such a block blends both
# voices into a single "average speaker", which is the dominant cause of the
# single-speaker output. We therefore split each Whisper segment into short,
# voicing-aligned windows and cluster those, so speaker changes *inside* a block
# are recoverable.
_MIN_WINDOW_S = 1.2      # shortest admissible embedding window
_MAX_WINDOW_S = 3.0      # longest window before we force a split
_WINDOW_OVERLAP_S = 0.5  # hop overlap between consecutive windows
_VOICING_RMS_FLOOR = 1e-3


def _split_segment_windows(
    audio: np.ndarray,
    sample_rate: int,
    start_sample: int,
    end_sample: int,
) -> List[Tuple[int, int]]:
    """Splits ``[start_sample, end_sample)`` into short overlapping voicing windows.

    Returns a list of ``(win_start, win_end)`` sample ranges whose length is
    bounded by ``[_MIN_WINDOW_S, _MAX_WINDOW_S]`` and that only cover voiced
    (non-silent) regions. A short trailing window is merged into the previous one
    so we never emit a sub-``_MIN_WINDOW_S`` sliver. When the range is shorter
    than the minimum it is returned as a single window (the caller still embeds
    it if it clears the energy check in ``compute_speaker_embedding``).
    """
    span = end_sample - start_sample
    min_len = int(_MIN_WINDOW_S * sample_rate)
    max_len = int(_MAX_WINDOW_S * sample_rate)
    hop = max(min_len // 2, int((_MAX_WINDOW_S - _WINDOW_OVERLAP_S) * sample_rate))

    if span <= max_len:
        return [(start_sample, end_sample)]

    windows: List[Tuple[int, int]] = []
    pos = start_sample
    while pos < end_sample:
        win_end = min(pos + max_len, end_sample)
        if end_sample - win_end < min_len and windows:
            # Fold the short tail into the previous window.
            prev_start, _ = windows[-1]
            windows[-1] = (prev_start, end_sample)
            break
        # Skip windows whose RMS is effectively silence (breaths, gaps).
        chunk = audio[pos:win_end]
        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) if chunk.size else 0.0
        if rms >= _VOICING_RMS_FLOOR and (win_end - pos) >= min_len:
            windows.append((pos, win_end))
        pos += hop
    if not windows:
        windows.append((start_sample, end_sample))
    return windows


def _cluster_speaker_segments(
    segment_embeddings: List[np.ndarray],
    threshold: Optional[float] = None,
    expected_speakers: Optional[int] = None,
) -> List[int]:
    """
    Clusters speaker segment embeddings with order-independent agglomerative
    (average-linkage) merging over *centered* cosine similarity.

    A fixed absolute threshold on raw embeddings collapses distinct voices into a
    single "Speaker 1" cluster (inter-speaker similarity is inflated by the
    common human-voice component). When ``threshold`` is None an adaptive cut is
    derived per recording, and ``expected_speakers`` (typically the number of
    named participants) acts as a hard floor on how far clustering may collapse.

    Returns cluster labels [0, 1, 0, 2...] aligned with ``segment_embeddings``.
    """
    return cluster_speaker_embeddings(
        segment_embeddings,
        threshold=threshold,
        expected_speakers=expected_speakers,
    )


@router.post("/transcribe_diarize")
async def transcribe_diarize(
    request: TranscriptionDiarizeRequest,
    authorization: Optional[str] = Header(None),
    x_server_token: Optional[str] = Header(None)
):
    verify_auth_token(authorization, x_server_token)
    model_name = request.model_name or "base"
    temp_file = None
    voice_sample_files: List[str] = []

    try:
        _ensure_transcription_stack()
        if torch is None or whisper is None:
            detail = _WHISPER_IMPORT_ERROR or _TRANSCRIPTION_INSTALL_ERROR or "unknown error"
            raise HTTPException(
                status_code=503,
                detail=f"Whisper inference stack is unavailable: {detail}",
            )
        requested_device = (request.device or "auto").lower().strip()
        if requested_device in ("auto", ""):
            device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        elif requested_device.startswith("cuda") and not (torch is not None and torch.cuda.is_available()):
            device = "cpu"
        else:
            device = requested_device

        manager = state.registry.get_manager(model_name=model_name, device=device)

        audio_bytes = base64.b64decode(request.audio_b64, validate=False)
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio payload.")

        original_ext = ""
        if request.filename and "." in request.filename:
            original_ext = Path(request.filename).suffix.lower()
        allowed_exts = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".webm", ".mp4", ".mkv"}
        safe_suffix = original_ext if original_ext in allowed_exts else ".wav"

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix)
        try:
            temp_file.write(audio_bytes)
        finally:
            temp_file.close()

        with manager.lock:
            manager.last_used_time = time.time()
            if manager.loaded_model_name != model_name:
                manager._load_whisper_model(model_name)

        if manager.model is None:
            raise HTTPException(status_code=500, detail=f"Model '{model_name}' failed to load.")

        # 1. Perform full transcription with timestamped segments
        transcribe_args = {
            "language": request.language,
            "task": request.task,
            "fp16": request.fp16 if request.fp16 is not None else (device == "cuda"),
            "word_timestamps": False,
        }
        whisper_result = manager.model.transcribe(temp_file.name, **transcribe_args)
        raw_segments = whisper_result.get("segments", [])

        if not raw_segments:
            text = whisper_result.get("text", "").strip()
            speaker = request.participants[0] if (request.participants and len(request.participants) > 0) else "Speaker 1"
            return {
                "turns": [{
                    "speaker": speaker,
                    "start": 0.0,
                    "end": 0.0,
                    "text": text
                }],
                "text": f"[{speaker}]: {text}" if text else ""
            }

        # 2. Load audio waveform for segment slicing (FFmpeg + soundfile fallback)
        full_audio = _decode_audio_with_fallback(temp_file.name)
        sr = whisper.audio.SAMPLE_RATE

        # 3. Extract speaker embeddings for reference voice samples if provided
        reference_embeddings: Dict[str, np.ndarray] = {}
        if request.voice_samples:
            for speaker_name, sample_b64 in request.voice_samples.items():
                if not sample_b64:
                    continue
                try:
                    sample_bytes = base64.b64decode(sample_b64, validate=False)
                    sf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                    try:
                        sf.write(sample_bytes)
                    finally:
                        sf.close()
                    voice_sample_files.append(sf.name)

                    sample_audio = _decode_audio_with_fallback(sf.name)
                    if len(sample_audio) > 0:
                        ref_emb = _extract_audio_embedding(sample_audio, sr)
                        if float(np.linalg.norm(ref_emb)) > 1e-8:
                            reference_embeddings[speaker_name] = ref_emb
                except Exception as ex:
                    ASCIIColors.warning(f"Failed to process voice sample for '{speaker_name}': {ex}")

        # 4. Extract speaker embeddings per SHORT WINDOW.
        #    Whisper blocks frequently contain more than one voice. Embedding a
        #    whole block averages them into one "mean speaker", which is why the
        #    whole transcript collapsed to a single "Speaker 1". We split each
        #    block into short voicing windows, embed each window, and carry the
        #    block's text proportionally so each window becomes its own turn.
        segment_embeddings: List[np.ndarray] = []
        valid_segments: List[Dict[str, Any]] = []

        for seg in raw_segments:
            seg_start_s = float(seg.get("start", 0.0))
            seg_end_s = float(seg.get("end", seg_start_s + 1.0))
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue

            start_sample = int(seg_start_s * sr)
            end_sample = min(len(full_audio), int(seg_end_s * sr))

            # Need at least 0.25 seconds of audio to extract a stable embedding.
            if end_sample - start_sample < int(0.25 * sr):
                start_sample = max(0, start_sample)
                end_sample = min(len(full_audio), start_sample + int(0.5 * sr))

            if end_sample - start_sample <= 0:
                continue

            windows = _split_segment_windows(full_audio, sr, start_sample, end_sample)
            # Distribute the block's words across its windows proportionally to
            # window duration so each window carries the text spoken in it.
            words = seg_text.split()
            total_span = max(1, end_sample - start_sample)
            cum_len = 0
            assigned_words_upto = 0
            for w_idx, (w_start, w_end) in enumerate(windows):
                cum_len += (w_end - w_start)
                if w_idx == len(windows) - 1:
                    word_slice = words[assigned_words_upto:]
                else:
                    target = int(round(len(words) * cum_len / total_span))
                    target = min(len(words), max(assigned_words_upto, target))
                    word_slice = words[assigned_words_upto:target]
                    assigned_words_upto = target
                win_text = " ".join(word_slice).strip()

                seg_audio = full_audio[w_start:w_end]
                if len(seg_audio) == 0:
                    continue

                emb = _extract_audio_embedding(seg_audio, sr)
                if float(np.linalg.norm(emb)) < 1e-8:
                    # Silence/too-short: skip so it does not pollute clustering.
                    continue
                segment_embeddings.append(emb)
                valid_segments.append({
                    "start": w_start / sr,
                    "end": w_end / sr,
                    "text": win_text,
                })

        if not valid_segments:
            text = whisper_result.get("text", "").strip()
            speaker = request.participants[0] if (request.participants and len(request.participants) > 0) else "Speaker 1"
            return {
                "turns": [{
                    "speaker": speaker,
                    "start": 0.0,
                    "end": 0.0,
                    "text": text
                }],
                "text": f"[{speaker}]: {text}" if text else ""
            }

        # 5. Cluster segment embeddings into distinct voices.
        #    When named participants are supplied, treat their count as the
        #    expected speaker count so clustering can never collapse two voices
        #    into a single "Speaker 1" cluster (the reported single-speaker bug).
        expected_speakers = None
        if request.participants:
            expected_speakers = len([p for p in request.participants if p])
            if expected_speakers < 1:
                expected_speakers = None
        cluster_labels = _cluster_speaker_segments(
            segment_embeddings,
            threshold=None,
            expected_speakers=expected_speakers,
        )

        # 6. Map clusters to names: enrolment voice samples (argmax + confidence
        #    floor, no duplicate names), then participants in chronological
        #    order of appearance, then generic "Speaker N".
        cluster_to_speaker: Dict[int, str] = {}
        assigned_speakers: Set[str] = set()

        if reference_embeddings:
            reference_matches = match_clusters_to_references(
                segment_embeddings, cluster_labels, reference_embeddings,
                confidence_floor=0.35,
            )
            for c_lbl, matched_name in reference_matches.items():
                cluster_to_speaker[c_lbl] = matched_name
                assigned_speakers.add(matched_name)

        participants_pool = [p for p in (request.participants or []) if p not in assigned_speakers]
        participant_idx = 0
        speaker_counter = 1

        seen_clusters: List[int] = []
        for c_lbl in cluster_labels:
            if c_lbl not in seen_clusters:
                seen_clusters.append(c_lbl)

        for c_lbl in seen_clusters:
            if c_lbl in cluster_to_speaker:
                continue
            if participant_idx < len(participants_pool):
                chosen_name = participants_pool[participant_idx]
                participant_idx += 1
            else:
                chosen_name = f"Speaker {speaker_counter}"
                speaker_counter += 1
            cluster_to_speaker[c_lbl] = chosen_name
            assigned_speakers.add(chosen_name)

        # 7. Build structured turns and merge contiguous segments by the same speaker
        turns: List[Dict[str, Any]] = []

        for idx, seg in enumerate(valid_segments):
            c_lbl = cluster_labels[idx]
            speaker_name = cluster_to_speaker.get(c_lbl, "Speaker 1")
            seg_start = round(float(seg.get("start", 0.0)), 2)
            seg_end = round(float(seg.get("end", seg_start + 1.0)), 2)
            seg_text = str(seg.get("text", "")).strip()

            if not seg_text:
                continue

            # Merge with preceding turn if same speaker and gap is small (<= 2.0s)
            if turns and turns[-1]["speaker"] == speaker_name and seg_start - turns[-1]["end"] <= 2.0:
                turns[-1]["text"] += " " + seg_text
                turns[-1]["end"] = seg_end
            else:
                turns.append({
                    "speaker": speaker_name,
                    "start": seg_start,
                    "end": seg_end,
                    "text": seg_text
                })

        # Format full dialogue script
        formatted_script = "\n".join([f"[{t['speaker']}]: {t['text']}" for t in turns])

        return {
            "turns": turns,
            "text": formatted_script
        }

    except HTTPException:
        raise
    except Exception as e:
        trace_exception(e)
        raise HTTPException(status_code=500, detail=f"Whisper diarization failed: {e}")
    finally:
        if temp_file is not None:
            Path(temp_file.name).unlink(missing_ok=True)
        for vf in voice_sample_files:
            Path(vf).unlink(missing_ok=True)


app.include_router(router)

if __name__ == "__main__":
    # 🚀 Provision the heavy transcription stack in the background so the HTTP
    # server binds and becomes reachable immediately. torch/torchaudio/
    # openai-whisper install while the daemon already answers /status and /ps;
    # the /transcribe endpoints await _ensure_transcription_stack() when needed.
    threading.Thread(
        target=_ensure_transcription_stack,
        name="whisper-stack-install",
        daemon=True,
    ).start()

    # 🎬 Bootstrap FFmpeg in the background too, and report the outcome so the
    # operator always knows whether decoding will work and why/why not.
    def _ffmpeg_bootstrap():
        _ensure_ffmpeg()
        rep = _FFMPEG_REPORT
        if rep.get("binary"):
            ASCIIColors.green(f"[ffmpeg] Using FFmpeg binary: {rep['binary']}")
        else:
            msg = "[ffmpeg] No working FFmpeg found."
            if rep.get("install_attempted"):
                msg += f" Auto-install failed: {rep.get('install_error') or 'unknown'}"
            if rep.get("fallback_available"):
                msg += " Pure-Python soundfile fallback is available for WAV inputs."
            else:
                msg += " No fallback available; compressed audio will be rejected."
            ASCIIColors.warning(msg)

    threading.Thread(target=_ffmpeg_bootstrap, name="ffmpeg-bootstrap", daemon=True).start()

    import uvicorn
    parser = argparse.ArgumentParser(description="Whisper STT Shared Daemon Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9633)
    parser.add_argument("--cache-dir", type=str, required=True)
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Directory for Whisper model weights (defaults to cache-dir).",
    )
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--batch-window", type=float, default=0.02)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--pid-file", type=str, default=None)
    args = parser.parse_args()

    cache_path = Path(args.cache_dir).resolve()
    cache_path.mkdir(parents=True, exist_ok=True)

    models_path = Path(args.models_dir).resolve() if args.models_dir else cache_path
    models_path.mkdir(parents=True, exist_ok=True)

    pid_file_path = Path(args.pid_file).resolve() if args.pid_file else cache_path / "whisper_server.pid"
    try:
        pid_file_path.write_text(str(os.getpid()), encoding="utf-8")
    except Exception as pid_err:
        ASCIIColors.warning(f"Could not write PID file {pid_file_path}: {pid_err}")

    auth_token = args.token
    token_file = cache_path / "whisper_server.token"
    if not auth_token:
        if token_file.exists():
            try:
                auth_token = token_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass
        if not auth_token:
            auth_token = secrets.token_hex(16)
            try:
                fd = os.open(str(token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(auth_token)
            except Exception:
                token_file.write_text(auth_token, encoding="utf-8")

    state = ServerState(
        models_cache_dir=cache_path,
        auth_token=auth_token,
        batch_window=args.batch_window,
        max_batch_size=args.max_batch_size,
        models_dir=models_path,
    )

    ASCIIColors.cyan("--- Whisper STT Shared Server ----------------------------------")
    ASCIIColors.green(f"Host:Port      : http://{args.host}:{args.port}")
    ASCIIColors.green(f"Cache Path     : {cache_path}")
    ASCIIColors.green(f"Models Path    : {models_path}")
    ASCIIColors.green(f"Micro-Batching : window={args.batch_window}s, max_batch={args.max_batch_size}")
    ASCIIColors.green(f"Auth Protected : {'Yes' if auth_token else 'No'}")
    ASCIIColors.cyan("----------------------------------------------------------------")

    uvicorn.run(app, host=args.host, port=args.port, reload=False, log_level="warning")