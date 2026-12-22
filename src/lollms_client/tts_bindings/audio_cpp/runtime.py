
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

def detect_accel() -> str:
    if sys.platform == "darwin":
        return "metal"
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def _system_key() -> str:
    return {"win32": "windows", "darwin": "darwin"}.get(sys.platform, "linux")


def choose_asset(names: List[str], system: str, machine: str, accel: str) -> Optional[str]:
    """Selects the best release archive for the host.

    audio.cpp publishes several CPU instruction profiles (``fast`` / ``balance``
    / ``portable``) and one archive per accelerator. ``balance`` is preferred
    when available because it runs on virtually every modern x64 CPU.
    """
    sysk = {"windows": ("win",), "linux": ("linux", "ubuntu"), "darwin": ("darwin", "macos", "mac")}[system]
    arm = machine.lower() in ("arm64", "aarch64")

    def ok(n: str) -> bool:
        low = n.lower()
        if not (low.endswith(".zip") or low.endswith(".tar.gz") or low.endswith(".tgz")):
            return False
        if not any(t in low for t in sysk):
            return False
        if system != "darwin" and (("arm64" in low or "aarch64" in low) != arm):
            return False
        # The Windows CUDA runtime archive is a companion DLL bundle, not a CLI
        return "runtime" not in low
        return True

    candidates = [n for n in names if ok(n)]
    if not candidates:
        return None

    if accel == "cpu":
        pick = [n for n in candidates if not any(t in n.lower() for t in ACCEL_TOKENS if t != "cpu")]
        # prefer balance, then portable, then fast
        for profile in ("balance", "portable", "fast"):
            hits = [n for n in pick if profile in n.lower()]
            if hits:
                return sorted(hits, key=len)[0]
        return sorted(pick, key=len)[0] if pick else None

    hits = [n for n in candidates if accel in n.lower()]
    if not hits and system == "darwin":
        hits = candidates  # macOS ships a single Metal build
    return sorted(hits, key=len)[0] if hits else None


def find_companion_runtime(names: List[str], system: str) -> Optional[str]:
    """Windows CUDA builds need the separate ``*-cuda-runtime`` archive."""
    if system != "windows":
        return None
    hits = [n for n in names if "cuda" in n.lower() and "runtime" in n.lower()]
    return sorted(hits, key=len)[0] if hits else None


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


def run_env(cli: Path) -> dict:
    """Environment for spawning the CLI: shared libs live next to the binary,
    and eSpeak-ng paths are provided when found on the host."""
    env = dict(os.environ)
    if sys.platform.startswith("linux"):
        env["LD_LIBRARY_PATH"] = f"{cli.parent}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
    elif sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = f"{cli.parent}{os.pathsep}{env.get('DYLD_LIBRARY_PATH', '')}"
    else:
        env["PATH"] = f"{cli.parent}{os.pathsep}{env.get('PATH', '')}"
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


def _download(url: str, dst: Path, progress: Progress):
    dst.parent.mkdir(parents=True, exist_ok=True)
    progress(f"downloading {url.rsplit('/', 1)[-1]}")
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "lollms_client-audio_cpp"}) as resp:
        resp.raise_for_status()
        with open(dst, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                if chunk:
                    fh.write(chunk)


def _extract(archive: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest)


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

def install_runtime(root: Path, accel: str = "auto", progress: Progress = print) -> Path:
    """Downloads and extracts a prebuilt ``audiocpp_cli`` into ``root``.

    Falls back to a CMake build when no compatible asset exists and the host
    has a toolchain.
    """
    root.mkdir(parents=True, exist_ok=True)
    accel = detect_accel() if accel in (None, "", "auto") else accel.strip().lower()
    system = _system_key()

    try:
        rel = requests.get(API, timeout=30, headers={"Accept": "application/vnd.github+json"}).json()
    except Exception as exc:
        raise RuntimeError(f"could not query audio.cpp releases: {exc}") from exc

    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
    name = choose_asset(list(assets), system, platform.machine(), accel)
    if not name:
        progress(f"no prebuilt asset for {system}/{platform.machine()}/{accel}; trying a source build")
        try:
            cli = build_from_source(root, progress, accel)
            _mark_executable(cli)
            (root / "current.json").write_text(json.dumps({"audiocpp_cli": str(cli)}), encoding="utf-8")
            return cli
        except Exception as exc:
            raise RuntimeError(
                f"no prebuilt audio.cpp asset for {system}/{platform.machine()}/{accel} and source build failed: {exc}"
            ) from exc

    dest = root / "bin" / rel.get("tag_name", "latest")
    archive = root / "dl" / name
    _download(assets[name], archive, progress)
    _extract(archive, dest)

    # Windows CUDA needs the companion runtime (CUDA DLLs) in the same folder.
    if system == "windows" and accel == "cuda":
        companion = find_companion_runtime(list(assets), system)
        if companion:
            rt_archive = root / "dl" / companion
            _download(assets[companion], rt_archive, progress)
            _extract(rt_archive, dest)

    cli = _find_cli(dest) or _find_any_binary(dest)
    if not cli:
        raise RuntimeError(f"no audiocpp_cli binary found inside {name}")
    _mark_executable(cli)
    (root / "current.json").write_text(json.dumps({"audiocpp_cli": str(cli), "accel": accel}), encoding="utf-8")
    progress(f"audio.cpp CLI ready: {cli}")
    return cli


def ensure_cli(
    root: Path,
    explicit: Optional[str],
    auto_install: bool,
    accel: str,
    progress: Progress,
) -> Path:
    """Resolves an existing CLI or (optionally) installs a prebuilt one."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"audiocpp_cli_path does not exist: {p}")
        return p

    env_cli = os.environ.get("AUDIOCPP_CLI")
    if env_cli and Path(env_cli).exists():
        return Path(env_cli)

    cur = root / "current.json"
    if cur.exists():
        try:
            p = Path(json.loads(cur.read_text(encoding="utf-8"))["audiocpp_cli"])
            if p.exists():
                return p
        except Exception:
            pass

    for candidate in (root / "bin", root):
        if candidate.exists():
            found = _find_cli(candidate) or _find_any_binary(candidate)
            if found:
                return found

    if not auto_install:
        raise RuntimeError("audiocpp_cli is not installed and auto_install is off (run install_runtime)")
    return install_runtime(root, accel, progress)
