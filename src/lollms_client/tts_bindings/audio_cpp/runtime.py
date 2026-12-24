
"""Locates / installs the audio.cpp native CLI (``audiocpp_cli``).

audio.cpp ships prebuilt archives on GitHub Releases, so the common path needs
no compiler and no Python ML stack. When a prebuilt is unavailable for the
host, :func:`build_from_source` provides a CMake fallback (requires git + cmake
+ a C++ toolchain).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Callable, List, Optional

import requests

Progress = Callable[[str], None]

REPO = "0xShug0/audio.cpp"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
GIT_URL = f"https://github.com/{REPO}.git"

ACCEL_TOKENS = ("cuda", "vulkan", "metal", "rocm", "hip", "sycl", "cpu")
EXE_NAME = "audiocpp_cli.exe" if sys.platform == "win32" else "audiocpp_cli"


# ── Platform helpers ─────────────────────────────────────────────────────────

def _has_shared_lib(names: tuple[str, ...]) -> bool:
    """Checks whether a shared library is resolvable on the host.

    Looks through ``ctypes.util.find_library`` and the loader cache
    (``ldconfig -p``) plus the usual library directories. Used to detect the
    CUDA/NCCL stack before choosing a CUDA build that would fail to link.
    """
    import ctypes.util

    for name in names:
        if ctypes.util.find_library(name):
            return True
    if sys.platform.startswith("linux"):
        try:
            out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=10).stdout or ""
            if any(n.lower() in out.lower() for n in names):
                return True
        except Exception:
            pass
        search = ("/usr/lib", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib", "/usr/local/cuda/lib64",
                  "/opt/conda/lib", "/usr/lib64")
        for d in search:
            if not os.path.isdir(d):
                continue
            try:
                entries = os.listdir(d)
            except OSError:
                continue
            if any(any(n.lower() in e.lower() for n in names) for e in entries):
                return True
    return False


def _cuda_stack_usable() -> bool:
    """The Linux CUDA build is linked against NCCL + CUDA runtime.

    audio.cpp publishes no NCCL asset, so the CUDA CLI only runs where NCCL is
    already present (e.g. Colab images). NVIDIA driver presence
    (``nvidia-smi``) is NOT enough — without ``libnccl.so.2`` the binary exits
    127 with "cannot open shared object file".
    """
    if sys.platform == "darwin":
        return False
    if not shutil.which("nvidia-smi"):
        return False
    if sys.platform.startswith("linux"):
        return _has_shared_lib(("nccl", "libnccl.so.2", "libnccl.so"))
    return True  # Windows CUDA zips bundle their own DLLs


def _vulkan_usable() -> bool:
    if sys.platform == "darwin":
        return False
    if sys.platform.startswith("linux"):
        return _has_shared_lib(("vulkan", "libvulkan.so.1", "libvulkan.so"))
    return bool(shutil.which("vulkaninfo")) or _has_shared_lib(("vulkan-1",))


def detect_accel() -> str:
    """Best local backend for this host, downgrading when prerequisites are missing."""
    if sys.platform == "darwin":
        return "metal"
    if shutil.which("nvidia-smi") and _cuda_stack_usable():
        return "cuda"
    if _vulkan_usable():
        return "vulkan"
    return "cpu"


def _accel_fallbacks(accel: str) -> List[str]:
    """Ordered list of backends to try when an install cannot be made to run."""
    order = [accel]
    for alt in ("vulkan", "cpu"):
        if alt not in order:
            order.append(alt)
    return order


_LOADER_ERROR_TOKENS = (
    "glibc_",
    "glibcxx_",
    "version `",
    "error while loading shared libraries",
    "cannot open shared object file",
    "not found (required by",
)


def _cli_probe(cli: Path) -> tuple[bool, str]:
    """Runs the CLI with a harmless flag and reports ``(runnable, detail)``.

    The purpose is to detect a binary whose shared libraries cannot be
    resolved (exit 127 / dynamic-linker error). Any other outcome means the
    process started — even if it exits non-zero on an unsupported flag or
    prints nothing — so it is considered runnable. ``detail`` carries the exit
    code and a short output snippet for diagnostics.
    """
    resolved = cli.resolve()
    detail = ""
    for flag in ("--version", "--help", "-h"):
        try:
            proc = subprocess.run(
                [str(resolved), flag],
                capture_output=True,
                text=True,
                timeout=60,
                env=run_env(resolved),
                cwd=str(resolved.parent),
            )
        except Exception as exc:
            return False, f"exec failed: {exc}"
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
        snippet = combined.splitlines()[0][:300] if combined else ""
        detail = f"rc={proc.returncode}" + (f": {snippet}" if snippet else "")
        low = combined.lower()
        if any(tok in low for tok in _LOADER_ERROR_TOKENS) or proc.returncode == 127:
            return False, detail
        return True, detail
    return False, detail or "no probe flag produced a result"


def _cli_runs(cli: Path) -> bool:
    """Self-check: can the extracted CLI actually load its shared libraries?"""
    ok, _ = _cli_probe(cli)
    return ok


def _host_glibc_version() -> Optional[tuple[int, int]]:
    """Best-effort host glibc version from ``ldd --version`` (Linux only)."""
    if not sys.platform.startswith("linux"):
        return None
    import re as _re

    try:
        out = subprocess.run(["ldd", "--version"], capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    text = (out.stdout or "") + (out.stderr or "")
    versions = _re.findall(r"(\d+)\.(\d+)", text)
    if not versions:
        return None
    major, minor = versions[-1]
    return int(major), int(minor)


def _diagnose_loader_error(detail: str) -> Optional[tuple[str, List[str]]]:
    """Turns a dynamic-linker error into an admin-facing ``(cause, advice)`` pair.

    Returns ``None`` when the detail does not look like a loader failure. The
    advice list is meant to be shown verbatim to whoever maintains the server.
    """
    low = (detail or "").lower()
    import re as _re

    m = _re.search(r"glibc[_-]?(\d+)\.(\d+)", low)
    if m and ("not found" in low or "version" in low):
        need = f"{m.group(1)}.{m.group(2)}"
        host = _host_glibc_version()
        host_s = f"{host[0]}.{host[1]}" if host else "an older version"
        return (
            f"this host's glibc is {host_s}, but the audio.cpp prebuilt requires glibc {need}",
            [
                "glibc is the core C library and cannot be upgraded with apt/pip — it requires an OS upgrade.",
                "Upgrade to a newer distribution (e.g. Ubuntu 24.04 LTS or Debian trixie) and reinstall.",
                "Alternatively build audio.cpp from source on this host (needs git, cmake and g++ >= 11): "
                "clone https://github.com/0xShug0/audio.cpp and build the audiocpp_cli target.",
                "Or keep using another STT backend (e.g. 'whisper') until the OS is upgraded.",
            ],
        )
    if "libgomp.so.1" in low:
        return ("the GNU OpenMP runtime is missing", ["Install it: sudo apt install -y libgomp1"])
    if "libvulkan.so.1" in low or ("vulkan" in low and "not found" in low):
        return (
            "the Vulkan loader is missing (needed by the vulkan backend)",
            ["Install it: sudo apt install -y libvulkan1 vulkan-tools",
             "Or let the installer fall back to the CPU build."],
        )
    if "libnccl.so.2" in low:
        return (
            "the CUDA build needs NCCL, which audio.cpp does not ship",
            ["Install NCCL (e.g. `sudo apt install -y libnccl2 libnccl-dev`) or use the CPU/Vulkan backend.",
             "NCCL only exists on CUDA images such as Google Colab by default."],
        )
    if "glibcxx_" in low or "libstdc++" in low:
        return (
            "the host C++ runtime (libstdc++) is older than the one the binary was built with",
            ["Upgrade the GCC runtime: sudo apt install -y libstdc++6 (or a newer libstdc++6 package).",
             "If that is not enough, upgrade the OS or build audio.cpp from source."],
        )
    return None


def _is_glibc_mismatch(detail: str) -> bool:
    """True when the loader error reports a GLIBC version this host lacks.

    Such a mismatch affects every audio.cpp prebuilt equally (they share the
    build distro), so the installer can abort instead of downloading more.
    """
    import re as _re

    return bool(_re.search(r"glibc[_-]?\d+\.\d+", (detail or "").lower()))


def _format_install_failure(header: str, tried: List[str], diagnosis: Optional[tuple[str, List[str]]]) -> str:
    lines = [header]
    if tried:
        lines.append("Tried: " + "; ".join(tried))
    if diagnosis:
        cause, advice = diagnosis
        lines.append(f"Diagnosis: {cause}")
        lines.append("Recommendations:")
        lines.extend(f"  {i}. {a}" for i, a in enumerate(advice, 1))
    return "\n".join(lines)


def _system_key() -> str:
    return {"win32": "windows", "darwin": "darwin"}.get(sys.platform, "linux")


# Archive name shape: ``audio-v<ver>-<kind>-<platform>-<arch>-<accel>[-variant]``
# where <kind> is ``bin`` (executables), ``lib`` (shared libs only, NO CLI) or
# ``cudart`` (CUDA runtime companion).
_PROFILE_ORDER = ("balance", "portable", "fast")


def _is_bin_asset(name: str) -> bool:
    return "-bin-" in name.lower()


def _is_cudart_asset(name: str) -> bool:
    return "-cudart-" in name.lower()


def _cuda_tag(name: str) -> Optional[str]:
    """Extracts the versioned ``cuda12.8`` tag from an archive name, if any.

    Skips the unversioned ``cudart`` token so the CUDA runtime companion keeps
    resolving to the same CUDA version as the CLI archive.
    """
    low = name.lower()
    start = 0
    while True:
        idx = low.find("cuda", start)
        if idx == -1:
            return None
        end = idx + 4
        while end < len(low) and (low[end].isdigit() or low[end] == "."):
            end += 1
        tag = low[idx:end].rstrip(".")  # "cuda12.8." -> "cuda12.8" at ".tar.gz"
        if len(tag) > 4:
            return tag
        start = idx + 4


def _host_match(name: str, system: str, machine: str) -> bool:
    sysk = {"windows": ("win",), "linux": ("linux", "ubuntu"), "darwin": ("darwin", "macos", "mac")}[system]
    low = name.lower()
    if not (low.endswith(".zip") or low.endswith(".tar.gz") or low.endswith(".tgz")):
        return False
    if not any(t in low for t in sysk):
        return False
    arm = machine.lower() in ("arm64", "aarch64")
    if ("arm64" in low or "aarch64" in low) != arm:
        return False
    return True


def _profile_rank(name: str) -> int:
    low = name.lower()
    for i, profile in enumerate(_PROFILE_ORDER):
        if profile in low:
            return i
    return len(_PROFILE_ORDER)


def choose_asset(names: List[str], system: str, machine: str, accel: str) -> Optional[str]:
    """Selects the best release ``bin`` archive (the one shipping the CLI) for the host.

    audio.cpp publishes executables under ``-bin-``, shared libraries under
    ``-lib-`` (no CLI!) and CUDA runtime bundles under ``-cudart-``. Several CPU
    instruction profiles exist (``balance`` / ``portable`` / ``fast``);
    ``balance`` is preferred because it runs on virtually every modern x64 CPU.
    Candidates are ordered by (profile rank, then publish order) so the choice
    stays deterministic and never depends on archive-name length.
    """
    candidates = [n for n in names if _host_match(n, system, machine) and _is_bin_asset(n)]
    if not candidates:
        return None

    if accel == "cpu":
        pick = [n for n in candidates if not any(t in n.lower() for t in ACCEL_TOKENS if t != "cpu")]
    else:
        pick = [n for n in candidates if accel in n.lower()]

    if not pick and system == "darwin":
        # macOS ships one build per architecture (arm64 = Metal, x64 = CPU).
        # When the requested accelerator has no dedicated build, fall back to
        # the same-architecture macOS archive instead of failing the install.
        arm = machine.lower() in ("arm64", "aarch64")
        pick = [
            n
            for n in names
            if _is_bin_asset(n)
            and any(t in n.lower() for t in ("darwin", "macos", "mac"))
            and ("arm64" in n.lower() or "aarch64" in n.lower()) == arm
        ]

    if not pick:
        return None
    return sorted(pick, key=lambda n: (_profile_rank(n), names.index(n)))[0]


def find_companion_runtime(names: List[str], system: str, machine: str, bin_asset: str) -> Optional[str]:
    """CUDA builds need the matching ``-cudart-`` archive (CUDA shared libs) next to the CLI."""
    tag = _cuda_tag(bin_asset)
    if not tag:
        return None
    hits = [
        n
        for n in names
        if _host_match(n, system, machine)
        and _is_cudart_asset(n)
        and _cuda_tag(n) == tag
    ]
    return hits[0] if hits else None


def find_espeak() -> tuple[Optional[str], Optional[str]]:
    """Locates an installed eSpeak-ng shared library and data directory.

    audio.cpp reads ``AUDIOCPP_ESPEAK_LIBRARY`` / ``AUDIOCPP_ESPEAK_DATA`` for
    families that phonemize with eSpeak (Kokoro, Piper, ...). Returns
    ``(library_path, data_dir)``; either may be ``None`` when not found. The
    caller's own env overrides always win.
    """
    lib_names = (
        ("espeak-ng.dll", "libespeak-ng.dll")
        if sys.platform == "win32"
        else ("libespeak-ng.dylib",) if sys.platform == "darwin"
        else ("libespeak-ng.so", "libespeak-ng.so.1")
    )
    lib = None
    data = None

    # 0) espeakng-loader (pip package bundling the DLL + espeak-ng-data on every
    # OS — no build tools). Checked first so a pipmaster install "just works".
    try:
        import espeakng_loader  # type: ignore

        lib = str(espeakng_loader.get_library_path()) or None
        data = str(espeakng_loader.get_data_path()) or None
    except Exception:
        pass

    # 1) explicit env from the user overrides the bundled loader
    lib = os.environ.get("AUDIOCPP_ESPEAK_LIBRARY") or lib
    data = os.environ.get("AUDIOCPP_ESPEAK_DATA") or data
    if lib and data:
        return lib, data

    def _dir_has_data(d: str) -> bool:
        try:
            return bool(d) and os.path.isdir(d) and any(
                os.path.exists(os.path.join(d, f)) for f in ("phontab", "phonindex", "espeak-ng-data")
            )
        except Exception:
            return False

    search_dirs = []
    if lib:
        search_dirs.append(os.path.dirname(lib))
    # audio.cpp install dir (library sometimes bundled next to the CLI)
    try:
        search_dirs.append(str(cli_parent_dir()))
    except Exception:
        pass

    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("LOCALAPPDATA")):
            if base:
                search_dirs.append(os.path.join(base, "eSpeak NG"))
                search_dirs.append(os.path.join(base, "espeak-ng"))
    else:
        search_dirs += ["/usr/lib", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib", "/opt/homebrew/lib",
                        "/opt/local/lib"]

    # PATH lookup for the executable (its sibling dir holds the lib/data)
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe:
        search_dirs.append(os.path.dirname(exe))

    if not lib:
        for d in search_dirs:
            for nm in lib_names:
                cand = os.path.join(d, nm)
                if os.path.isfile(cand):
                    lib = cand
                    break
            if lib:
                break

    if not data:
        for d in search_dirs:
            for sub in ("espeak-ng-data", os.path.join("espeak-ng", "espeak-ng-data"),
                        os.path.join("lib", "espeak-ng-data")):
                cand = os.path.join(d, sub)
                if _dir_has_data(cand):
                    data = cand
                    break
            if data:
                break
        if not data and sys.platform == "win32" and exe:
            cand = os.path.join(os.path.dirname(exe), "espeak-ng-data")
            if _dir_has_data(cand):
                data = cand

    return lib, data


def ensure_espeak(install: bool = True) -> tuple[Optional[str], Optional[str]]:
    """Ensures an eSpeak-ng library + data dir are available.

    Uses :func:`find_espeak` first (env / espeakng-loader / system paths). When
    nothing is found and ``install`` is on, installs the pure-wheel
    ``espeakng-loader`` package through **pipmaster** (no compiler, no system
    package manager) and retries. Returns ``(library_path, data_dir)``; either
    may be ``None`` if provisioning failed.
    """
    lib, data = find_espeak()
    if lib and data:
        return lib, data
    if not install:
        return lib, data
    try:
        import pipmaster as pm  # type: ignore

        pm.ensure_packages(["espeakng-loader"])
    except Exception:
        return lib, data
    return find_espeak()


def cli_parent_dir() -> Path:
    """Best-effort directory of the installed audiocpp_cli (for asset lookup)."""
    cur = os.path.join(str(Path.home()), ".lollms_client", "audio_cpp", "current.json")
    try:
        data = json.loads(Path(cur).read_text(encoding="utf-8"))
        p = Path(data.get("audiocpp_cli", ""))
        if p.exists():
            return p.parent
    except Exception:
        pass
    return Path.home() / ".lollms_client" / "audio_cpp" / "bin"


def _lib_dirs(cli: Path) -> List[str]:
    """Directories that may hold shared libraries shipped alongside the CLI."""
    dirs = [cli.parent]
    for sub in ("lib", "libs", "lib64"):
        cand = cli.parent / sub
        if cand.is_dir():
            dirs.append(cand)
    return [str(d) for d in dirs]


def run_env(cli: Path) -> dict:
    """Environment for spawning the CLI: shared libs live next to the binary,
    and eSpeak-ng paths are provided when found on the host."""
    env = dict(os.environ)
    libdirs = os.pathsep.join(_lib_dirs(cli))
    if sys.platform.startswith("linux"):
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{libdirs}{os.pathsep}{prev}" if prev else libdirs
    elif sys.platform == "darwin":
        prev = env.get("DYLD_LIBRARY_PATH", "")
        env["DYLD_LIBRARY_PATH"] = f"{libdirs}{os.pathsep}{prev}" if prev else libdirs
    else:
        prev = env.get("PATH", "")
        env["PATH"] = f"{libdirs}{os.pathsep}{prev}" if prev else libdirs
    lib, data = ensure_espeak(install=True)
    if lib:
        env["AUDIOCPP_ESPEAK_LIBRARY"] = lib
    if data:
        env["AUDIOCPP_ESPEAK_DATA"] = data
    return env


def list_devices_json(cli: Path, timeout_s: int = 30) -> List[dict]:
    """Runs ``audiocpp_cli --list-devices --json`` and returns parsed devices.

    Each entry is normalized to ``{name, backend, index, memory_mb, raw}`` when
    possible; the raw CLI objects are preserved under ``raw``.
    """
    import json as _json

    try:
        proc = subprocess.run(
            [str(cli), "--list-devices", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=run_env(cli),
        )
    except Exception:
        return []
    txt = (proc.stdout or "").strip()
    if not txt:
        return []
    try:
        data = _json.loads(txt)
    except Exception:
        # Tolerate a preamble before the JSON body.
        start = txt.find("[")
        if start == -1:
            start = txt.find("{")
        if start == -1:
            return []
        try:
            data = _json.loads(txt[start:])
        except Exception:
            return []
    items = data if isinstance(data, list) else data.get("devices", []) if isinstance(data, dict) else []
    out: List[dict] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or item.get("ggml_name") or item.get("device_name")
                or item.get("description") or f"device{idx}")
        backend = (item.get("backend") or item.get("type") or "").lower()
        memory_mb = None
        for key in ("memory_mb", "vram_mb", "total_mb", "memory"):
            if key in item and isinstance(item[key], (int, float)):
                memory_mb = int(item[key])
                break
        out.append({
            "name": str(name),
            "backend": backend,
            "index": item.get("index", idx) if isinstance(item.get("index", idx), int) else idx,
            "memory_mb": memory_mb,
            "raw": item,
        })
    return out


def probe_devices(cli: Path, timeout_s: int = 30) -> str:
    """Runs ``audiocpp_cli --list-devices`` and returns the raw output."""
    try:
        proc = subprocess.run(
            [str(cli), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=run_env(cli),
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:  # pragma: no cover - diagnostic helper
        return f"(failed to probe devices: {exc})"


def probe_version(cli: Path, timeout_s: int = 30) -> str:
    """Runs ``audiocpp_cli --version`` (best effort) to confirm the binary runs."""
    try:
        proc = subprocess.run(
            [str(cli), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=run_env(cli),
        )
        return ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines()[0] if proc.stdout or proc.stderr else ""
    except Exception:
        return ""


# ── Archive handling ─────────────────────────────────────────────────────────

def _find_cli(folder: Path) -> Optional[Path]:
    hits = [
        p
        for p in folder.rglob("*")
        if p.is_file() and p.name.lower() in ("audiocpp_cli", "audiocpp_cli.exe")
    ]
    return sorted(hits, key=lambda p: len(str(p)))[0] if hits else None


def _find_any_binary(folder: Path) -> Optional[Path]:
    """Fallback: the server binary also understands the same families."""
    hits = [
        p
        for p in folder.rglob("*")
        if p.is_file() and p.name.lower() in ("audiocpp_server", "audiocpp_server.exe")
    ]
    return sorted(hits, key=lambda p: len(str(p)))[0] if hits else None


def _download(url: str, dst: Path, progress: Progress, expected_size: Optional[int] = None, retries: int = 2):
    """Streams ``url`` to ``dst`` atomically.

    Writes to a ``.part`` sibling, validates the received byte count against
    ``expected_size`` (from the release metadata, when known), then renames the
    file into place. A truncated/aborted transfer raises and leaves no partial
    file behind, so the next attempt cannot silently reuse a corrupt archive.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        progress(f"downloading {url.rsplit('/', 1)[-1]}" + (f" (attempt {attempt})" if attempt > 1 else ""))
        try:
            received = 0
            with requests.get(url, stream=True, timeout=120,
                              headers={"User-Agent": "lollms_client-audio_cpp"}) as resp:
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        if chunk:
                            fh.write(chunk)
                            received += len(chunk)
            if expected_size is not None and received != expected_size:
                raise RuntimeError(
                    f"incomplete download: got {received} bytes, expected {expected_size}"
                )
            if received == 0:
                raise RuntimeError("download produced an empty file")
            os.replace(part, dst)
            return
        except Exception as exc:
            last_exc = exc
            try:
                part.unlink()
            except OSError:
                pass
    raise RuntimeError(f"failed to download {url.rsplit('/', 1)[-1]}: {last_exc}") from last_exc


def _extract(archive: Path, dest: Path):
    """Extracts ``archive`` into ``dest``; a corrupt archive is deleted and reported."""
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)
        else:
            with tarfile.open(archive) as tf:
                try:
                    tf.extractall(dest, filter="data")
                except TypeError:  # Python < 3.11.4: no filter parameter
                    tf.extractall(dest)
    except Exception as exc:
        try:
            archive.unlink()
        except OSError:
            pass
        raise RuntimeError(f"corrupt or truncated archive {archive.name}: {exc}") from exc


def _mark_executable(path: Path):
    if sys.platform != "win32":
        try:
            path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        except Exception:
            pass


def build_from_source(root: Path, progress: Progress, backend: str = "cpu") -> Path:
    """Fallback build (only used when no prebuilt is available and tools exist)."""
    for tool in ("git", "cmake"):
        if not shutil.which(tool):
            raise RuntimeError(f"building audio.cpp needs '{tool}' in PATH (install a prebuilt instead)")
    src = root / "src"
    if not (src / "CMakeLists.txt").exists():
        progress("cloning audio.cpp")
        subprocess.run(["git", "clone", "--recursive", "--depth", "1", GIT_URL, str(src)], check=True)
    build_dir = src / "build"
    cmake_args = ["cmake", "-S", str(src), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    if backend == "cuda":
        cmake_args.append("-DAUDIOCPP_CUDA=ON")
    elif backend == "vulkan":
        cmake_args.append("-DAUDIOCPP_VULKAN=ON")
    progress("configuring audio.cpp (cmake)")
    subprocess.run(cmake_args, check=True)
    progress("building audiocpp_cli - several minutes")
    subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release", "--target", "audiocpp_cli", "-j"], check=True)
    cli = _find_cli(build_dir)
    if not cli:
        raise RuntimeError("build finished but audiocpp_cli was not found")
    return cli


# ── Public entry points ──────────────────────────────────────────────────────

def _extract_asset(
    name: str,
    assets: dict,
    sizes: dict,
    asset_names: List[str],
    system: str,
    machine: str,
    root: Path,
    tag: str,
    progress: Progress,
) -> Optional[Path]:
    """Downloads + extracts one asset (and its cudart companion); returns the CLI."""
    dest = root / "bin" / tag
    archive = root / "dl" / name
    _download(assets[name], archive, progress, sizes.get(name))
    _extract(archive, dest)

    companion = find_companion_runtime(asset_names, system, machine, name)
    if companion:
        progress(f"downloading companion {companion}")
        rt_archive = root / "dl" / companion
        _download(assets[companion], rt_archive, progress, sizes.get(companion))
        _extract(rt_archive, dest)

    cli = _find_cli(dest)
    if cli:
        _mark_executable(cli)
        # Shared libraries are resolved via LD_LIBRARY_PATH (Linux), so ensure
        # the executable bit on any extracted .so/.dylib sibling.
        if sys.platform != "win32":
            for path in dest.rglob("*"):
                if not path.is_file():
                    continue
                name_low = path.name.lower()
                if name_low.endswith((".so", ".dylib")) or ".so." in name_low:
                    _mark_executable(path)
    return cli


def install_runtime(root: Path, accel: str = "auto", progress: Progress = print) -> Path:
    """Downloads and extracts a prebuilt ``audiocpp_cli`` into ``root``.

    CUDA builds on Linux need the host's CUDA/NCCL stack (audio.cpp ships no
    NCCL). If the extracted binary cannot load its shared libraries the
    installer retries with the next self-contained backend (vulkan -> cpu).
    Falls back to a CMake build when no compatible asset exists.
    """
    root.mkdir(parents=True, exist_ok=True)
    accel = detect_accel() if accel in (None, "", "auto") else accel.strip().lower()
    system = _system_key()

    try:
        rel = requests.get(API, timeout=30, headers={"Accept": "application/vnd.github+json"}).json()
    except Exception as exc:
        raise RuntimeError(f"could not query audio.cpp releases: {exc}") from exc

    release_assets = rel.get("assets", [])
    assets = {a["name"]: a["browser_download_url"] for a in release_assets}
    sizes = {a["name"]: a.get("size") for a in release_assets}
    asset_names = list(assets)
    machine = platform.machine()
    tag = rel.get("tag_name", "latest")

    tried: List[str] = []
    any_prebuilt = False
    for candidate_accel in _accel_fallbacks(accel):
        name = choose_asset(asset_names, system, machine, candidate_accel)
        if not name:
            progress(f"no prebuilt asset for {system}/{machine}/{candidate_accel}")
            continue
        any_prebuilt = True
        tried.append(name)
        try:
            cli = _extract_asset(name, assets, sizes, asset_names, system, machine, root, tag, progress)
        except RuntimeError as exc:
            progress(f"failed to fetch {name}: {exc}; trying next backend")
            continue
        if not cli:
            progress(f"{name} did not contain audiocpp_cli; trying next backend")
            continue
        ok, detail = _cli_probe(cli)
        if ok:
            (root / "current.json").write_text(
                json.dumps({"audiocpp_cli": str(cli), "accel": candidate_accel}), encoding="utf-8"
            )
            progress(f"audio.cpp CLI ready: {cli} (backend {candidate_accel})")
            return cli
        tried[-1] = f"{name} [{detail}]"
        try:
            cli.unlink()
        except OSError:
            pass
        diagnosis = _diagnose_loader_error(detail)
        if diagnosis and _is_glibc_mismatch(detail):
            cause, _ = diagnosis
            progress(f"{name} cannot run on this host: {cause}")
            raise RuntimeError(
                _format_install_failure(
                    f"audio.cpp cannot be installed on {system}/{machine}: {cause}.", tried, diagnosis
                )
            )
        if diagnosis:
            progress(f"{name} cannot run on this host: {diagnosis[0]}; trying next backend")
        else:
            progress(f"{name} cannot load its shared libraries on this host ({detail}); trying next backend")

    if any_prebuilt:
        # A prebuilt existed but none could load on this host. A source build
        # is not a reliable escape hatch (audio.cpp's tree may not compile),
        # so surface the real problem instead of a confusing C++ error.
        last_detail = tried[-1] if tried else ""
        diagnosis = _diagnose_loader_error(last_detail)
        raise RuntimeError(
            _format_install_failure(
                f"no runnable audio.cpp prebuilt for {system}/{machine}/{accel}; "
                "the binaries cannot load their shared libraries on this host",
                tried,
                diagnosis,
            )
        )

    progress(f"no prebuilt asset for {system}/{machine}/{accel}; trying a source build")
    try:
        cli = build_from_source(root, progress, accel)
        _mark_executable(cli)
        (root / "current.json").write_text(json.dumps({"audiocpp_cli": str(cli), "accel": "source"}), encoding="utf-8")
        return cli
    except Exception as exc:
        raise RuntimeError(
            f"no prebuilt audio.cpp asset for {system}/{machine}/{accel} and source build failed: {exc}"
        ) from exc


def _discard_broken_cli(root: Path, cli: Optional[Path]) -> None:
    """Removes a cached CLI that cannot load its shared libraries and forgets it."""
    cur = root / "current.json"
    try:
        if cur.exists():
            cur.unlink()
    except OSError:
        pass
    if cli is not None:
        try:
            cli.unlink()
        except OSError:
            pass


def ensure_cli(
    root: Path,
    explicit: Optional[str],
    auto_install: bool,
    accel: str,
    progress: Progress,
) -> Path:
    """Resolves an existing runnable CLI or (optionally) installs a prebuilt one.

    A cached/recorded binary that fails the ``--version`` self-check (e.g. a
    CUDA build whose NCCL/CUDA libs are missing on this host) is discarded so
    the caller can reinstall a self-contained backend instead of failing every
    transcription with exit 127.
    """
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"audiocpp_cli_path does not exist: {p}")
        return p

    env_cli = os.environ.get("AUDIOCPP_CLI")
    if env_cli and Path(env_cli).exists():
        return Path(env_cli)

    cur = root / "current.json"
    cached: Optional[Path] = None
    if cur.exists():
        try:
            p = Path(json.loads(cur.read_text(encoding="utf-8"))["audiocpp_cli"])
            if p.exists():
                cached = p
        except Exception:
            pass

    if cached is not None:
        if _cli_runs(cached):
            return cached
        progress(f"cached audio.cpp CLI cannot load its shared libraries ({cached.name}); reinstalling")
        _discard_broken_cli(root, cached)

    for candidate in (root / "bin", root):
        if candidate.exists():
            found = _find_cli(candidate) or _find_any_binary(candidate)
            if found and _cli_runs(found):
                return found
            if found:
                _discard_broken_cli(root, found)

    if not auto_install:
        raise RuntimeError("audiocpp_cli is not installed and auto_install is off (run install_runtime)")
    return install_runtime(root, accel, progress)
