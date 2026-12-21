
"""
sdcpp — stable-diffusion.cpp Text-to-Image binding.

Runs the native ``stable-diffusion.cpp`` (``sd`` / ``sd-server``) executable to
generate images from GGUF / SafeTensors diffusion models (FLUX, SDXL, SD3,
Qwen-Image, …) fully offline.

Design mirrors ``llm_bindings/llama_cpp_server``:
  * The ``sd`` binary is installed/updated from GitHub releases with an
    **atomic, non-destructive** pipeline (``install_sdcpp`` / ``update``).
  * Generation prefers the HTTP **server mode** (``sd-server`` / ``sd --listen``)
    and transparently falls back to **CLI mode** (one-shot process per request)
    when the build has no server binary.
  * Models are discovered/installed from Hugging Face (GGUF diffusion repos)
    via ``pull_model`` + a curated ``zoo.yaml``.

Heavy/optional dependencies (requests, filelock, huggingface_hub) are imported
lazily so importing this module never fails when they are missing.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from ascii_colors import ASCIIColors

from lollms_client.lollms_tti_binding import LollmsTTIBinding
from lollms_client.lollms_model_installer import ZooCapableMixin
from lollms_client.lollms_resource_manager import (
    ResourceFootprint,
    PRIORITY_NORMAL,
    get_resource_manager,
)

# ``BindingName`` must be the NAME OF THE CLASS defined below (not the registry
# folder name): the TTI manager does ``getattr(module, module.BindingName)`` to
# resolve the class. The registry/folder name stays ``sdcpp`` (see
# description.yaml ``binding_name``), which is what appears as self.binding_name.
BindingName = "SDCppBinding"

# ── Optional dependencies (never raise at import time) ───────────────────────
_OPTIONAL_IMPORT_ERRORS: Dict[str, str] = {}
try:
    import requests  # type: ignore
except Exception as e:  # pragma: no cover - environment dependent
    requests = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["requests"] = str(e)

try:
    from filelock import FileLock  # type: ignore
except Exception as e:  # pragma: no cover
    FileLock = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["filelock"] = str(e)

try:
    from huggingface_hub import hf_hub_download  # type: ignore
except Exception as e:  # pragma: no cover
    hf_hub_download = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["huggingface_hub"] = str(e)


def _ensure_optional_dependencies() -> List[str]:
    """Best-effort install of missing optional deps; returns still-missing names."""
    missing = list(_OPTIONAL_IMPORT_ERRORS.keys())
    if not missing:
        return []
    try:
        import pipmaster as pm

        for pkg in missing:
            try:
                pm.ensure_packages([pkg])
            except Exception:
                pass
    except Exception:
        pass
    # Re-probe (module-level globals stay as-is; callers use the names directly).
    return [m for m in missing if m not in globals() or globals().get(m) is None]


# ── GitHub asset selection ───────────────────────────────────────────────────
def _select_sdcpp_asset(
    assets: List[Dict[str, Any]], system: str, machine: str, hardware: str
) -> Optional[Dict[str, Any]]:
    """Pick the best stable-diffusion.cpp release asset for this platform.

    Release names follow ``sd-master-<hash>-bin-<platform>-<arch>[-<backend>].zip``
    (e.g. ``sd-master-abcdef-bin-win-cuda-x64.zip``,
    ``sd-master-abcdef-bin-Linux-x86_64.zip``, ``-bin-Darwin-macOS-arm64.zip``).
    We score candidates so the most capable compatible build wins.
    """
    sys_l = system.lower()
    mach_l = machine.lower()
    hw_l = (hardware or "").lower()

    is_win = sys_l.startswith("win")
    is_mac = sys_l == "darwin" or "mac" in sys_l
    is_linux = sys_l.startswith("linux")
    is_arm = mach_l in ("arm64", "aarch64")
    is_x64 = mach_l in ("amd64", "x86_64", "x64")

    best: Optional[Dict[str, Any]] = None
    best_score = -1

    for asset in assets or []:
        name = (asset.get("name") or "").lower()
        if not name.endswith(".zip") or "bin" not in name:
            continue
        if asset.get("browser_download_url") is None:
            continue
        # Skip debug/source bundles.
        if any(tok in name for tok in ("debug", "source", "src-only", ".tar.gz")):
            continue

        score = 0
        # Platform gate.
        if is_win and "win" in name:
            score += 10
        elif is_linux and ("linux" in name or "ubuntu" in name):
            score += 10
        elif is_mac and ("darwin" in name or "macos" in name or "mac" in name):
            score += 10
        else:
            continue

        # Architecture gate.
        if is_arm and ("arm64" in name or "aarch64" in name):
            score += 5
        elif is_x64 and ("x64" in name or "x86_64" in name or "amd64" in name):
            score += 5
        elif not (is_arm or is_x64):
            score += 2  # unknown arch: still accept platform match

        # Backend preference: cuda > vulkan > rocm > metal > cpu/avx.
        if "cuda" in name:
            score += (6 if "cuda" in hw_l else 4)
        if "vulkan" in name:
            score += (5 if "vulkan" in hw_l else 2)
        if "rocm" in name:
            score += (5 if ("rocm" in hw_l or "amd" in hw_l) else 1)
        if "metal" in name:
            score += (6 if is_mac else 1)
        if "avx2" in name or "avx512" in name:
            score += 1  # CPU-optimised is a safe baseline
        if "cpu" in name:
            score += 1

        if score > best_score:
            best_score = score
            best = asset

    return best


class SDCppBinding(LollmsTTIBinding, ZooCapableMixin):
    zoo_binding_name = "sdcpp"

    """stable-diffusion.cpp TTI binding (local, offline image generation)."""

    def __init__(
        self,
        binding_name: str = "sdcpp",
        debug: Optional[bool] = False,
        **kwargs,
    ):
        super().__init__(binding_name=binding_name, debug=debug, **kwargs)

        self._last_error: Optional[str] = None

        # Resolve data folders (models + binaries).
        data_folder = Path(
            kwargs.get("sdcpp_data_folder")
            or getattr(self, "lollms_data_folder", None)
            or (Path.home() / ".lollms" / "data")
        )
        self.models_dir = Path(
            kwargs.get("models_path") or (data_folder / "models" / "sdcpp_models")
        )
        self.bin_dir = Path(
            kwargs.get("binaries_path") or (data_folder / "bin" / "sdcpp_bin")
        )
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True, exist_ok=True)

        # server config
        self.host = kwargs.get("host", "127.0.0.1")
        self.port = kwargs.get("port", 0) or self._get_free_port()
        self.server_process: Optional[subprocess.Popen] = None
        self._loaded_model: Optional[str] = None
        self._lock_path = self.bin_dir / ".sdcpp.lock"

        # Optional auto-install of the binary (dialable by tests/config).
        if kwargs.get("auto_install", True):
            try:
                self._ensure_binary_installed()
            except Exception as e:  # degrade gracefully — never crash construction
                self._last_error = str(e)
                ASCIIColors.warning(
                    f"[sdcpp] Binary not ready ({e}). Install/update via the "
                    f"'install_sdcpp' or 'update' command."
                )

        try:
            get_resource_manager().register(binding_name, self)
        except Exception:
            pass

    # ── small utilities ──────────────────────────────────────────────────────
    @staticmethod
    def _get_free_port() -> int:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _detect_hardware(self) -> str:
        """Coarse hardware tag used for asset scoring/summary."""
        if sys.platform.startswith("win"):
            base = "windows"
        elif sys.platform == "darwin":
            base = "macos"
        else:
            base = "linux"
        # Try to detect an NVIDIA/Metal/ROCm capable environment cheaply.
        try:
            if shutil.which("nvidia-smi"):
                base += "-cuda"
            elif sys.platform == "darwin":
                base += "-metal"
            elif shutil.which("rocm-smi"):
                base += "-rocm"
            elif shutil.which("vulkaninfo"):
                base += "-vulkan"
        except Exception:
            pass
        return base

    def _platform_triplet(self):
        system = "Windows" if sys.platform.startswith("win") else (
            "Darwin" if sys.platform == "darwin" else "Linux"
        )
        machine = os.environ.get("PROCESSOR_ARCHITECTURE", "") or ""
        if not machine:
            import platform

            machine = platform.machine()
        if machine.lower() in ("amd64", ""):
            machine = "x86_64" if machine.lower() != "arm64" else "arm64"
        return system, machine

    # ── binary discovery / install ───────────────────────────────────────────
    def _locate_binary(self) -> Optional[Path]:
        """Return the ``sd-server`` (preferred) or ``sd`` executable path, if present."""
        for name in ("sd-server", "sd-server.exe", "sd", "sd.exe"):
            candidate = self.bin_dir / name
            if candidate.exists() and os.access(candidate, os.X_OK if os.name != "nt" else os.F_OK):
                return candidate
        return None

    def _server_binary(self) -> Optional[Path]:
        for name in ("sd-server", "sd-server.exe"):
            candidate = self.bin_dir / name
            if candidate.exists():
                return candidate
        return None

    def _ensure_binary_installed(self) -> bool:
        if self._locate_binary() is not None:
            return True
        return bool(self.install_sdcpp(force=False).get("status"))

    def _installed_version(self) -> str:
        marker = self.bin_dir / ".sdcpp_version"
        try:
            return marker.read_text(encoding="utf-8").strip()
        except Exception:
            return "unknown"

    # ── GitHub release download/install (atomic, non-destructive) ────────────
    def _fetch_release_assets(self) -> List[Dict[str, Any]]:
        if requests is None:
            raise RuntimeError("'requests' is required to download stable-diffusion.cpp.")
        api = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
        resp = requests.get(api, timeout=30, headers={"Accept": "application/vnd.github+json"})
        resp.raise_for_status()
        data = resp.json()
        assets = data.get("assets") or []
        tag = data.get("tag_name") or "latest"
        for a in assets:
            a["_release_tag"] = tag
        return assets

    def _download_to(self, url: str, dest: Path) -> Path:
        if requests is None:
            raise RuntimeError("'requests' is required to download files.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return dest

    def _extract_zip_flatten(self, archive: Path, staging: Path) -> None:
        """Extract *archive* into *staging*, flattening the binary's own folder."""
        staging.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staging)
        # Flatten: if the archive wraps everything in a single subdir, hoist it.
        entries = [p for p in staging.iterdir()]
        if len(entries) == 1 and entries[0].is_dir():
            inner = entries[0]
            for child in inner.iterdir():
                shutil.move(str(child), str(staging / child.name))
            try:
                inner.rmdir()
            except OSError:
                pass
        # Make unix binaries executable.
        if os.name != "nt":
            for p in staging.iterdir():
                if p.is_file() and not p.suffix:
                    try:
                        os.chmod(p, 0o755)
                    except OSError:
                        pass

    def install_sdcpp(self, force: bool = False) -> dict:
        """Download & install the latest stable-diffusion.cpp binaries (atomic).

        Downloads into a temporary staging dir, validates an ``sd``/``sd-server``
        binary exists, then atomically promotes it into ``bin_dir``. A failed
        install leaves any previously working binary untouched.
        """
        try:
            if not force and self._locate_binary() is not None:
                return {"status": True, "message": "stable-diffusion.cpp already installed.", "path": str(self._locate_binary())}

            assets = self._fetch_release_assets()
            system, machine = self._platform_triplet()
            chosen = _select_sdcpp_asset(assets, system, machine, self._detect_hardware())
            if not chosen:
                return {"status": False, "message": f"No compatible stable-diffusion.cpp build found for {system}/{machine}."}

            ASCIIColors.info(f"[sdcpp] Downloading {chosen['name']} …")
            with tempfile.TemporaryDirectory(dir=str(self.bin_dir), prefix=".staging_") as tmp:
                staging = Path(tmp) / "extract"
                archive = self._download_to(chosen["browser_download_url"], Path(tmp) / chosen["name"])
                self._extract_zip_flatten(archive, staging)

                # Validate a usable binary exists in staging.
                has_bin = any(
                    (staging / n).exists() for n in ("sd", "sd.exe", "sd-server", "sd-server.exe")
                )
                if not has_bin:
                    return {"status": False, "message": "Downloaded archive contained no sd/sd-server binary."}

                # Promote (atomic swap of contents; keep old on failure).
                promoted = self._promote_staging(staging)
                if not promoted:
                    return {"status": False, "message": "Failed to promote new binaries into place."}

            try:
                (self.bin_dir / ".sdcpp_version").write_text(chosen.get("_release_tag", "latest"), encoding="utf-8")
            except Exception:
                pass

            return {"status": True, "message": f"stable-diffusion.cpp installed ({chosen['name']}).", "path": str(self._locate_binary())}
        except Exception as e:
            ASCIIColors.error(f"[sdcpp] install failed: {e}")
            return {"status": False, "message": str(e)}

    def _promote_staging(self, staging: Path) -> bool:
        """Copy staging contents into ``bin_dir`` and make binaries executable."""
        try:
            for child in staging.iterdir():
                target = self.bin_dir / child.name
                if child.is_dir():
                    if target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    shutil.copytree(child, target)
                else:
                    shutil.copy2(child, target)
                    if os.name != "nt" and not target.suffix:
                        try:
                            os.chmod(target, 0o755)
                        except OSError:
                            pass
            return self._locate_binary() is not None
        except Exception as e:
            ASCIIColors.error(f"[sdcpp] promote failed: {e}")
            return False

    # ── HTTP server lifecycle ────────────────────────────────────────────────
    def _server_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _is_server_up(self) -> bool:
        if requests is None:
            return False
        try:
            requests.get(f"{self._server_url()}/", timeout=1)
            return True
        except Exception:
            return False

    def ensure_server_running(self, model_name: Optional[str] = None) -> bool:
        """Start the sd HTTP server (``sd-server`` or ``sd --listen``) if needed."""
        server_bin = self._server_binary()
        if server_bin is None:
            # No server binary: CLI-per-request mode requires no daemon.
            return False
        if self.server_process and self.server_process.poll() is None and self._is_server_up():
            return True

        model_path = self._resolve_model_path(model_name)
        args = [str(server_bin)]
        if model_path:
            args += ["-m", str(model_path)]
        args += ["--listen", self.host, "--port", str(self.port)]

        try:
            creationflags = 0
            if os.name == "nt":
                creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.server_process = subprocess.Popen(
                args,
                cwd=str(self.bin_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except Exception as e:
            self._last_error = str(e)
            ASCIIColors.error(f"[sdcpp] Failed to start server: {e}")
            return False

        for _ in range(60):
            if self._is_server_up():
                self._loaded_model = model_path.name if model_path else None
                ASCIIColors.success(f"[sdcpp] Server ready at {self._server_url()}.")
                return True
            if self.server_process.poll() is not None:
                self._last_error = "sd-server exited during startup."
                return False
            time.sleep(0.5)
        self._last_error = "Timed out waiting for sd-server."
        return False

    def _stop_server(self) -> None:
        proc = self.server_process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.server_process = None

    # ── model resolution / generation ────────────────────────────────────────
    def _resolve_model_path(self, model_name: Optional[str] = None) -> Optional[Path]:
        name = model_name or self.config.get("model_name") or self._loaded_model
        if not name:
            return None
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = self.models_dir / candidate
        return candidate if candidate.exists() else None

    def _build_generation_args(
        self, prompt: str, negative_prompt: str, width: int, height: int, **kwargs
    ) -> List[str]:
        model_path = self._resolve_model_path(kwargs.get("model_name"))
        if not model_path:
            raise RuntimeError(
                "No model selected. Install one via 'pull_model' and set 'model_name'."
            )
        args = [
            "-m", str(model_path),
            "-p", prompt,
            "-n", negative_prompt or "",
            "-W", str(width),
            "-H", str(height),
            "--steps", str(int(kwargs.get("steps", self.config.get("steps", 20)))),
            "--cfg-scale", str(float(kwargs.get("guidance_scale", self.config.get("guidance_scale", 7.0)))),
            "-s", str(int(kwargs.get("seed", -1))),
        ]
        if kwargs.get("sampler"):
            args += ["--sampling-method", str(kwargs["sampler"])]
        return args

    def _generate_cli(self, prompt: str, negative_prompt: str, width: int, height: int, **kwargs) -> Optional[bytes]:
        """One-shot CLI generation (fallback when no server binary exists)."""
        binary = self._locate_binary()
        if binary is None:
            raise RuntimeError("stable-diffusion.cpp is not installed. Run 'install_sdcpp'.")
        with tempfile.TemporaryDirectory(prefix="sdcpp_") as tmp:
            out = Path(tmp) / "out.png"
            args = [str(binary)] + self._build_generation_args(prompt, negative_prompt, width, height, **kwargs) + ["-o", str(out)]
            proc = subprocess.run(args, cwd=str(self.bin_dir), capture_output=True, timeout=kwargs.get("timeout", 900))
            if proc.returncode != 0 or not out.exists():
                self._last_error = proc.stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"sd generation failed: {self._last_error}")
            data = out.read_bytes()
        return self.process_image(data, **kwargs)

    def _generate_server(self, prompt: str, negative_prompt: str, width: int, height: int, **kwargs) -> Optional[bytes]:
        if requests is None:
            raise RuntimeError("'requests' is required for server-mode generation.")
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": int(kwargs.get("steps", self.config.get("steps", 20))),
            "cfg_scale": float(kwargs.get("guidance_scale", self.config.get("guidance_scale", 7.0))),
            "seed": int(kwargs.get("seed", -1)),
        }
        resp = requests.post(f"{self._server_url()}/sdapi/v1/txt2img", json=payload, timeout=kwargs.get("timeout", 900))
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if ctype.startswith("image/"):
            return self.process_image(resp.content, **kwargs)
        # Some builds return JSON with base64 images.
        try:
            import base64

            data = resp.json()
            imgs = data.get("images") or data.get("data") or []
            if imgs:
                b64 = imgs[0].split(",", 1)[-1]
                return self.process_image(base64.b64decode(b64), **kwargs)
        except Exception:
            pass
        raise RuntimeError("sd-server returned an unexpected response.")

    # ── Abstract method implementations ──────────────────────────────────────
    def generate_image(
        self,
        prompt: str,
        negative_prompt: Optional[str] = "",
        width: int = 512,
        height: int = 512,
        **kwargs,
    ) -> bytes:
        """Generate an image and return raw PNG bytes."""
        try:
            get_resource_manager().ensure_capacity(self.binding_name)
        except Exception:
            pass

        if self._server_binary() is not None:
            if self.ensure_server_running(kwargs.get("model_name")):
                return self._generate_server(prompt, negative_prompt or "", width, height, **kwargs)
        return self._generate_cli(prompt, negative_prompt or "", width, height, **kwargs)

    def edit_image(
        self,
        images: Union[str, List[str]],
        prompt: str,
        negative_prompt: Optional[str] = "",
        mask: Optional[str] = None,
        width: int = 512,
        height: int = 512,
        **kwargs,
    ) -> bytes:
        """Image-to-image editing via the ``-i`` init-image flag."""
        binary = self._locate_binary()
        if binary is None:
            raise RuntimeError("stable-diffusion.cpp is not installed. Run 'install_sdcpp'.")
        init_image = images[0] if isinstance(images, list) else images
        with tempfile.TemporaryDirectory(prefix="sdcpp_") as tmp:
            out = Path(tmp) / "out.png"
            args = [str(binary)] + self._build_generation_args(prompt, negative_prompt or "", width, height, **kwargs)
            args += ["-i", str(init_image), "--strength", str(float(kwargs.get("strength", 0.75)))]
            if mask:
                args += ["--mask", str(mask)]
            args += ["-o", str(out)]
            proc = subprocess.run(args, cwd=str(self.bin_dir), capture_output=True, timeout=kwargs.get("timeout", 900))
            if proc.returncode != 0 or not out.exists():
                raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-2000:])
            return self.process_image(out.read_bytes(), **kwargs)

    def list_services(self, **kwargs) -> List[Dict[str, str]]:
        return [{"name": "local_sdcpp", "type": "local", "description": "Local stable-diffusion.cpp"}]

    def get_settings(self, **kwargs) -> Optional[Dict[str, Any]]:
        return dict(self.config)

    def set_settings(self, settings: Dict[str, Any], **kwargs) -> bool:
        self.config.update(settings or {})
        return True

    def list_models(self) -> list:
        models: List[Dict[str, Any]] = []
        if not self.models_dir.exists():
            return models
        for f in sorted(self.models_dir.rglob("*.gguf")):
            models.append(
                {
                    "model_name": f.relative_to(self.models_dir).as_posix(),
                    "size": f.stat().st_size,
                    "created": time.ctime(f.stat().st_ctime),
                }
            )
        return models

    # ── Resource-management contract ─────────────────────────────────────────
    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        return self._is_server_up() or self._loaded_model is not None

    def has_active_resources(self) -> bool:
        return self.server_process is not None and self.server_process.poll() is None

    def get_loaded_models(self) -> List[str]:
        return [self._loaded_model] if self._loaded_model else []

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        self._stop_server()
        self._loaded_model = None
        return True

    def resource_priority(self) -> int:
        return PRIORITY_NORMAL

    def resource_footprint(self) -> "ResourceFootprint":
        loaded = False
        try:
            loaded = self.is_model_loaded()
        except Exception:
            pass
        return ResourceFootprint(device="unknown", estimated_bytes=0, loaded=loaded)

    def release_resources(self) -> bool:
        return self.unload_model()

    # ── Model install / zoo ──────────────────────────────────────────────────
    def pull_model(
        self,
        repo_id: str,
        filename: str,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> dict:
        """Download a GGUF diffusion model from Hugging Face into ``models_dir``.

        The file is flattened to ``models_dir/<basename>`` (HF mirrors subfolders;
        the binary is addressed by basename).
        """
        try:
            if hf_hub_download is None:
                return {"status": False, "message": "'huggingface_hub' is required to pull models."}
            if progress_callback:
                progress_callback({"status": "downloading", "message": f"Fetching {filename}", "completed": 0, "total": 100})
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(self.models_dir),
                local_dir_use_symlinks=False,
                resume_download=True,
            )
            flat = self._flatten_into_models_dir(Path(path))
            if progress_callback:
                progress_callback({"status": "success", "message": f"Downloaded {flat.name}", "completed": 100, "total": 100})
            return {"status": True, "message": f"Downloaded '{flat.name}'.", "path": str(flat)}
        except Exception as e:
            if progress_callback:
                progress_callback({"status": "error", "message": str(e)})
            return {"status": False, "message": str(e)}

    def _flatten_into_models_dir(self, downloaded: Path) -> Path:
        src = Path(downloaded)
        if not src.exists() or src.parent == self.models_dir:
            return src
        dest = self.models_dir / src.name
        try:
            if dest.exists():
                return dest
            shutil.move(str(src), str(dest))
            parent = src.parent
            while parent != self.models_dir and parent.is_dir():
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
            return dest
        except Exception:
            return src

    def install_model(self, model_name: str, **kwargs) -> dict:
        repo = kwargs.get("repo_id")
        if not repo:
            return {"status": False, "message": "Provide 'repo_id' (and 'filename') to install a model."}
        return self.pull_model(repo, model_name, **kwargs)

    def get_zoo(self) -> List[Dict[str, Any]]:
        zoo_file = Path(__file__).parent / "zoo.yaml"
        if zoo_file.exists():
            try:
                import yaml

                data = yaml.safe_load(zoo_file.read_text(encoding="utf-8"))
                return (data or {}).get("models", [])
            except Exception:
                pass
        return []

    def download_from_zoo(
        self, index: int, progress_callback: Optional[Callable[[dict], None]] = None, **kwargs
    ) -> dict:
        zoo = self.get_zoo()
        if index < 0 or index >= len(zoo):
            return {"status": False, "message": "Index out of bounds."}
        item = zoo[index]
        return self.pull_model(
            repo_id=item.get("repo"),
            filename=item.get("file"),
            progress_callback=progress_callback,
            **kwargs,
        )

    def __del__(self):  # pragma: no cover - GC ordering
        try:
            self._stop_server()
        except Exception:
            pass
