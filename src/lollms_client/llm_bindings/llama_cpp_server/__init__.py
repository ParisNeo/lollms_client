import subprocess
import sys
import os
import time
import threading
import base64
import shutil
import requests
import socket
import re
import platform
import zipfile
import tarfile
import json
import yaml
import atexit
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Callable, Tuple


import pipmaster as pm
from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.lollms_model_installer import ZooCapableMixin
from lollms_client.lollms_types import MSG_TYPE
from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_utilities import to_int, to_float, _convert_to_bool

# ── Optional dependencies ────────────────────────────────────────────────────
# The binding must stay IMPORTABLE even when an optional dependency is missing
# or ``pipmaster`` cannot reach PyPI (offline / restricted server). If import
# fails outright, ``LollmsLLMBindingManager._load_binding`` records a load error
# and ``create_binding`` raises, leaving ``LollmsClient.llm`` set to None and
# making EVERY binding command (including the maintenance-only ``update``)
# unreachable through the admin API. Core maintenance needs only stdlib +
# requests + yaml, so we never hard-fail on these optional packages here; they
# are imported lazily where actually used.
_OPTIONAL_IMPORT_ERRORS: Dict[str, str] = {}


def _get_zoo_hub():
    """Import the HF zoo hub lazily (keeps binding importable on bare installs)."""
    from . import zoo_hub  # type: ignore

    return zoo_hub


def _ensure_optional_dependencies() -> None:
    """Best-effort install of optional runtime dependencies via pipmaster."""
    try:
        pm.ensure_packages(
            ["openai", "huggingface_hub", "filelock", "tqdm", "psutil"]
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        ASCIIColors.warning(
            f"llama_cpp_server: could not ensure optional dependencies: {exc}"
        )


try:  # openai is required for generation but not for maintenance commands
    import openai
except Exception as _exc:  # pragma: no cover - environment dependent
    openai = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["openai"] = str(_exc)

try:
    from huggingface_hub import hf_hub_download
except Exception as _exc:  # pragma: no cover
    hf_hub_download = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["huggingface_hub"] = str(_exc)

try:
    from filelock import FileLock
except Exception as _exc:  # pragma: no cover
    FileLock = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["filelock"] = str(_exc)

try:
    from tqdm import tqdm
except Exception as _exc:  # pragma: no cover
    tqdm = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["tqdm"] = str(_exc)

try:
    import psutil
except Exception as _exc:  # pragma: no cover
    psutil = None  # type: ignore
    _OPTIONAL_IMPORT_ERRORS["psutil"] = str(_exc)

BindingName = "LlamaCppServerBinding"

# ─────────────────────────────────────────────────────────────────────────────
# Model zoo (module-level, thread-safe, cached)
# ─────────────────────────────────────────────────────────────────────────────

_ZOO_LOCK = threading.Lock()
_ZOO_CACHE: Optional[Dict[str, Any]] = None


def get_zoo(force_reload: bool = False) -> Dict[str, Any]:
    """Lazily load and cache the llama.cpp model zoo catalog.

    Reads ``zoo.yaml`` shipped next to this binding module and returns its
    parsed contents. The result is cached at module level and re-read only
    when ``force_reload`` is True.

    Returns:
        The parsed YAML mapping (empty dict if the file is missing or PyYAML
        is unavailable).
    """
    global _ZOO_CACHE
    with _ZOO_LOCK:
        if _ZOO_CACHE is not None and not force_reload:
            return _ZOO_CACHE

        zoo_path = Path(__file__).with_name("zoo.yaml")
        if yaml is None or not zoo_path.is_file():
            _ZOO_CACHE = {}
            return _ZOO_CACHE

        try:
            with zoo_path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            _ZOO_CACHE = data if isinstance(data, dict) else {}
        except Exception:
            _ZOO_CACHE = {}
        return _ZOO_CACHE


# ─────────────────────────────────────────────────────────────────────────────
# System capability detection (VRAM / RAM aware model configuration)
# ─────────────────────────────────────────────────────────────────────────────

def detect_system_capability() -> Dict[str, Any]:
    """Return a JSON-friendly snapshot of the host's deployment capability.

    Delegates to :func:`lollms_client.lollms_config_simple.detect_hardware`
    (which queries NVIDIA VRAM via ``nvidia-smi`` and total RAM) so the zoo and
    the "simple setup" wizard share one source of truth. Falls back to a
    conservative CPU profile if that module is unavailable.

    Returns a dict with: ``platform``, ``has_cuda``, ``gpu_name``,
    ``vram_gb``, ``unified_memory``, ``system_ram_gb``,
    ``effective_gpu_budget_gb`` and ``tier`` (``cpu|8gb|16gb|24gb|32gb+``).
    """
    try:
        from lollms_client.lollms_config_simple import detect_hardware
        hw = detect_hardware()
        return {
            "platform": hw.platform,
            "has_cuda": bool(hw.has_cuda),
            "gpu_name": hw.gpu_name,
            "vram_gb": round(float(hw.vram_gb), 2),
            "unified_memory": bool(hw.unified_memory),
            "system_ram_gb": round(float(hw.system_ram_gb), 2),
            "effective_gpu_budget_gb": round(float(hw.effective_gpu_budget_gb), 2),
            "tier": hw.tier_label(),
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        ASCIIColors.warning(
            f"[llama_cpp_server] Hardware detection unavailable ({exc}); "
            "falling back to CPU profile."
        )
        return {
            "platform": platform.system().lower(),
            "has_cuda": False,
            "gpu_name": "",
            "vram_gb": 0.0,
            "unified_memory": False,
            "system_ram_gb": 0.0,
            "effective_gpu_budget_gb": 0.0,
            "tier": "cpu",
        }


def adapt_config_to_hardware(
    recommended: Optional[Dict[str, Any]],
    hardware: Optional[Dict[str, Any]] = None,
    size_gb: Optional[float] = None,
    has_mmproj: bool = False,
) -> Dict[str, Any]:
    """Adapt a model's recommended launch config to the detected hardware.

    The zoo's ``recommended_config`` blocks are tuned for ~16 GB VRAM. When the
    host has less headroom this downscales context, KV-cache precision and (for
    tight budgets) offloads fewer layers; when it has plenty it can raise the
    context window. This is a pure function so it is easy to test and reuse.

    Args:
        recommended: The model's raw ``recommended_config`` (may be None/partial).
        hardware: Result of :func:`detect_system_capability` (None → detect now).
        size_gb: Approximate weights size of the chosen variant (for fit checks).
        has_mmproj: True when the model carries a vision projector.

    Returns:
        A launch-config dict (binding kwargs + ``sampling`` + ``fits`` +
        ``adaptations`` notes) ready to merge into a model profile.
    """
    cfg = dict(recommended or {})
    if hardware is None:
        hardware = detect_system_capability()

    budget = float(hardware.get("effective_gpu_budget_gb") or 0.0)
    adaptations: List[str] = []

    # ── Context window scaling ────────────────────────────────────────────────
    ctx = int(cfg.get("ctx_size") or 32768)
    if budget <= 0:
        # CPU-only: keep context modest to avoid swapping.
        max_ctx = 8192
    elif budget < 9:
        max_ctx = 8192
    elif budget < 16:
        max_ctx = 16384
    elif budget < 24:
        max_ctx = 32768
    else:
        max_ctx = ctx
    if ctx > max_ctx:
        cfg["ctx_size"] = max_ctx
        adaptations.append(f"context {ctx}→{max_ctx} to fit {budget:.0f} GiB budget")
    else:
        cfg["ctx_size"] = ctx

    # ── GPU offload / KV-cache precision ──────────────────────────────────────
    if budget <= 0:
        cfg["n_gpu_layers"] = 0
        adaptations.append("CPU-only: n_gpu_layers=0")
    else:
        cfg.setdefault("n_gpu_layers", -1)
        # If the model roughly exceeds the VRAM budget, keep the KV cache compact
        # and let mmap/CPU spill handle the overflow rather than crashing.
        if size_gb is not None and size_gb + 2.0 > budget:
            cfg["cache_type_k"] = "q4_0"
            cfg["cache_type_v"] = "q4_0"
            adaptations.append("tight VRAM: q4_0 KV cache to reduce footprint")
        else:
            cfg.setdefault("cache_type_k", "q8_0")
            cfg.setdefault("cache_type_v", "q8_0")

    cfg.setdefault("flash_attn", True)
    cfg.setdefault("n_parallel", 1)

    # ── Multimodal projector offload ──────────────────────────────────────────
    extra_args = list(cfg.get("extra_args") or [])
    if has_mmproj and budget and budget < 18:
        # On ≤16 GB cards keep the projector off the GPU unless already decided.
        if "--no-mmproj-offload" not in extra_args and cfg.get("mmproj_offload") is not True:
            extra_args.append("--no-mmproj-offload")
            adaptations.append("--no-mmproj-offload to preserve VRAM for weights")
    cfg["extra_args"] = extra_args

    # ── Fit verdict ───────────────────────────────────────────────────────────
    if budget <= 0:
        fits = False
    elif size_gb is None:
        fits = budget >= 8
    else:
        fits = (size_gb + 1.5) <= budget
    cfg["fits"] = fits
    cfg["adaptations"] = adaptations
    cfg["hardware_tier"] = hardware.get("tier", "cpu")
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_free_port(start_port: int = 9624, max_port: int = 10000) -> int:
    """
    Finds a free port on localhost.
    Race-condition safe-ish: We bind to it momentarily to verify availability.
    Real safety comes from the FileLock around the caller.
    """
    for port in range(start_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("localhost", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free ports available in range.")


_TRUE_TOKENS = frozenset({"true", "yes", "on", "1", "enabled"})
_FALSE_TOKENS = frozenset({"false", "no", "off", "0", "disabled"})
_REASONING_TOKENS = frozenset({"on", "off", "auto"})


def _normalize_reasoning_mode(value) -> Optional[str]:
    """Maps any boolean-ish or enum-ish config value to llama.cpp's on/off/auto enum.

    Returns None for None/empty/unrecognized values so callers can omit the flag
    (llama.cpp then applies its 'auto' default).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    text = str(value).strip().lower()
    if not text:
        return None
    if text in _REASONING_TOKENS:
        return text
    if text in _TRUE_TOKENS:
        return "on"
    if text in _FALSE_TOKENS:
        return "off"
    return None


def _is_booleanish(value) -> bool:
    """True when the value looks like a boolean token rather than a number."""
    if value is None or isinstance(value, bool):
        return isinstance(value, bool)
    text = str(value).strip().lower()
    return text in _TRUE_TOKENS or text in _FALSE_TOKENS


def _sanitize_system_images(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Enforces the OpenAI-compatible invariant: image content may only appear on
    user-role messages.

    Servers (OpenAI, vLLM, llama.cpp) reject the whole request with HTTP 400
    'System message cannot contain images.' when the system message carries
    image content. This guard extracts any system-role image blocks and moves
    them to the first user message (synthesizing one if none exists) so the
    vision context survives and the payload stays valid. No-op when clean.
    """
    def _extract_media(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        media: List[Dict[str, Any]] = []
        content = msg.get("content")
        if isinstance(content, list):
            texts: List[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif isinstance(part, dict) and part.get("type") in (
                    "image_url", "input_image", "video_url", "input_video",
                ):
                    media.append(part)
            if media:
                joined = "\n".join(t for t in texts if t.strip())
                msg["content"] = joined if joined else ""
        legacy_images = msg.pop("images", None)
        if legacy_images:
            media.extend(
                {"type": "image_url", "image_url": {"url": img}}
                if isinstance(img, str) else img
                for img in legacy_images
            )
        legacy_videos = msg.pop("videos", None)
        if legacy_videos:
            media.extend(
                {"type": "video_url", "video_url": {"url": vid}}
                if isinstance(vid, str) else vid
                for vid in legacy_videos
            )
        return media

    rescued: List[Dict[str, Any]] = []
    sanitized: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict) or str(msg.get("role", "")).lower() != "system":
            sanitized.append(msg)
            continue
        extracted = _extract_media(msg)
        if extracted:
            rescued.extend(extracted)
        sanitized.append(msg)

    if not rescued:
        return sanitized

    first_user_idx = next(
        (i for i, m in enumerate(sanitized) if isinstance(m, dict) and str(m.get("role", "")).lower() == "user"),
        None,
    )
    if first_user_idx is None:
        sanitized.append({"role": "user", "content": rescued})
        return sanitized

    target = sanitized[first_user_idx]
    content = target.get("content")
    if isinstance(content, str):
        target["content"] = [{"type": "text", "text": content}] + rescued
    elif isinstance(content, list):
        target["content"] = list(content) + rescued
    else:
        target["content"] = rescued
    return sanitized


def _encode_image(image_path_or_url: str) -> Optional[str]:
    """
    Encodes an image as a base64 data-URI for use in OpenAI-style vision payloads.
    Accepts local file paths, http(s) URLs, base64 data-URIs, or raw base64 strings.
    Returns None on failure.
    """
    try:
        if image_path_or_url.startswith("data:image/"):
            return image_path_or_url
        if len(image_path_or_url) > 1000 and not image_path_or_url.startswith(("http://", "https://", "/")):
            # Highly likely to be raw base64 data — default to JPEG
            return f"data:image/jpeg;base64,{image_path_or_url}"
        if image_path_or_url.startswith(("http://", "https://")):
            resp = requests.get(image_path_or_url, timeout=15)
            resp.raise_for_status()
            data = resp.content
            content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
        else:
            p = Path(image_path_or_url)
            if not p.exists():
                ASCIIColors.warning(f"Image not found: {image_path_or_url}")
                return None
            data = p.read_bytes()
            ext = p.suffix.lower().lstrip(".")
            content_type = {
                "jpg": "image/jpeg", "jpeg": "image/jpeg",
                "png": "image/png", "gif": "image/gif",
                "webp": "image/webp",
            }.get(ext, "image/jpeg")
        b64 = base64.b64encode(data).decode()
        return f"data:{content_type};base64,{b64}"
    except Exception as e:
        ASCIIColors.warning(f"Failed to encode image '{image_path_or_url[:100]}...': {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Release asset selection
# ─────────────────────────────────────────────────────────────────────────────

# Backend ranking per platform. Lower score = more preferred.
# llama.cpp publishes builds under names such as:
#   llama-b1234-bin-win-cpu-x64.zip
#   llama-b1234-bin-win-cuda-cu12.4-x64.zip
#   llama-b1234-bin-win-vulkan-x64.zip
#   llama-b1234-bin-ubuntu-x64.zip
#   llama-b1234-bin-macos-arm64.zip
# Older releases used ``avx2`` in Windows CPU names; modern ones use ``cpu``.
_WINDOWS_BACKEND_PRIORITY = (
    ("cuda", 0),
    ("vulkan", 1),
    ("hip", 2),
    ("sycl", 3),
    ("cpu", 4),
)


def _is_launcher_archive(name: str) -> bool:
    """True for auxiliary archives that are NOT the main server bundle.

    ``cudart-*`` archives ship only the CUDA runtime DLLs and never contain
    ``llama-server``; they must never be selected as the primary asset.
    """
    lower = name.lower()
    return "cudart" in lower or "cudart-" in lower


def _select_llama_asset(
    assets: List[Dict[str, Any]],
    system: str,
    machine: str,
    hardware: str,
) -> Optional[Dict[str, Any]]:
    """Picks the best ``llama-server`` release archive for this machine.

    Selection is token-based and tolerant of llama.cpp's evolving asset
    naming (``avx2`` → ``cpu``, ``cu11``/``cu12`` CUDA tags, new Vulkan/ROCm
    bundles). Auxiliary ``cudart`` packs are excluded from the primary pick.

    Args:
        assets: The ``assets`` list from a GitHub release payload.
        system: Result of ``platform.system()`` (``Windows``/``Linux``/``Darwin``).
        machine: Result of ``platform.machine()`` (e.g. ``AMD64``, ``arm64``).
        hardware: One of ``cuda`` / ``cpu`` / ``macos`` from ``detect_hardware``.

    Returns:
        The best-matching asset dict, or None when nothing fits.
    """
    system_lower = system.lower()
    machine_lower = (machine or "").lower()
    is_arm64 = machine_lower in ("arm64", "aarch64")
    is_x64 = ("x64" in machine_lower) or ("amd64" in machine_lower) or (machine_lower == "")

    best: Optional[Dict[str, Any]] = None
    best_score: Optional[int] = None

    for asset in assets:
        name = asset.get("name", "")
        lower = name.lower()
        if _is_launcher_archive(name):
            continue
        # Only runtime bundles ship the server binary.
        if "bin-" not in lower or not lower.endswith((".zip", ".tar.gz")):
            continue

        # ── Platform gate ──────────────────────────────────────────────────
        if system_lower == "windows":
            if "win" not in lower:
                continue
        elif system_lower == "linux":
            if "ubuntu" not in lower and "linux" not in lower:
                continue
        elif system_lower == "darwin":
            if "macos" not in lower:
                continue
        else:
            continue

        # ── Architecture gate ──────────────────────────────────────────────
        if system_lower == "darwin":
            if is_arm64 and "arm64" not in lower:
                continue
            if not is_arm64 and "x64" not in lower:
                continue
        elif is_arm64:
            if "arm64" not in lower and "aarch64" not in lower:
                continue
        elif "x64" not in lower:
            continue

        # ── Backend scoring ────────────────────────────────────────────────
        if system_lower == "windows":
            backend_score = len(_WINDOWS_BACKEND_PRIORITY) + 1
            for token, rank in _WINDOWS_BACKEND_PRIORITY:
                if token in lower:
                    backend_score = rank
                    break
            if hardware == "cuda":
                # A CUDA-capable machine must not silently fall back to a
                # non-CUDA bundle unless nothing else exists.
                if "cuda" not in lower:
                    backend_score += len(_WINDOWS_BACKEND_PRIORITY)
                elif "cu11" in lower:
                    backend_score += 1  # prefer cu12+ over legacy cu11
            elif hardware == "cpu":
                # Without a detected CUDA runtime, prefer the plain CPU build
                # (most portable). Vulkan stays as a fallback for machines that
                # have a GPU but no CUDA; CUDA/HIP builds need missing runtimes.
                if "cuda" in lower or "hip" in lower:
                    continue
                if "cpu" in lower:
                    backend_score = 0
                elif "vulkan" in lower:
                    backend_score = 1
        elif system_lower == "linux" and hardware == "cuda":
            # Prefer the plain/CPU ubuntu bundle for CPU inference, but if a
            # CUDA bundle exists it is usually named with 'cuda'/'rocm'.
            if "cuda" in lower:
                backend_score = 0
            else:
                backend_score = 4
        else:
            backend_score = 0

        # Prefer compressed tar.gz marginally over zip on Linux? Not important.
        score = backend_score
        if best_score is None or score < best_score:
            best_score = score
            best = asset

    return best


def _collect_runtime_pack_urls(assets: List[Dict[str, Any]], system: str) -> List[str]:
    """Returns download URLs for auxiliary runtime packs (e.g. CUDA cudart DLLs).

    Only Windows CUDA builds depend on a separate ``cudart`` archive for their
    runtime DLLs; we fetch it in addition to the main bundle so the server can
    actually start.
    """
    if system.lower() != "windows":
        return []
    urls: List[str] = []
    for asset in assets:
        name = asset.get("name", "")
        if _is_launcher_archive(name):
            urls.append(asset.get("browser_download_url", ""))
    return [u for u in urls if u]


# ─────────────────────────────────────────────────────────────────────────────
# Main Binding
# ─────────────────────────────────────────────────────────────────────────────

class LlamaCppServerBinding(LollmsLLMBinding, ZooCapableMixin):
    zoo_binding_name = "llama_cpp_server"

    """
    A fully-featured, process-safe lollms binding for llama.cpp server.

    Enhancements over the original:
      • Full support for all LollmsLLMBinding parameters (images, system_prompt,
        think / reasoning_effort / reasoning_summary flags, streaming callbacks …)
      • generate_from_messages() implemented.
      • Image encoding + multimodal chat payloads.
      • Idle-timeout enforced via a background watchdog thread.
      • Live context-size query from the running server (falls back to hardcoded list).
      • Improved tokenize / detokenize with path-normalisation and retry.
      • Richer ps() output sourced from live registry.
      • list_models() marks which models are currently running.
      • Atomic, crash-safe registry writes.
      • Comprehensive docstrings throughout.
    """

    # Command name → method mapping so dispatchers that introspect the class
    # (rather than only description.yaml) still resolve every declared command.
    available_commands: Dict[str, str] = {
        "update": "update",
        "pull_model": "pull_model",
        "bind_multimodal_model": "bind_multimodal_model",
        "unload_model": "unload_model",
        "binary_info": "binary_info",
        "build_from_source": "build_from_source",
        "list_binary_versions": "list_binary_versions",
        "install_binary_version": "install_binary_version",
    }

    # ──────────────────────────────────────────────────────────────────────────
    # Construction
    # ──────────────────────────────────────────────────────────────────────────

    def __init__(self, **kwargs):
        # The description.yaml declares launch-related knobs (ctx_size,
        # n_gpu_layers, n_threads, n_parallel, batch_size, flash_attn, mmap,
        # mlock, rope_*, tensor_split, main_gpu, cache_type_k/v, multimodal,
        # reasoning, reasoning_budget) under the per-profile
        # `model_input_parameters` block, so per-profile values flow here
        # inside `binding_config` and land in `kwargs` unchanged. Binding-level
        # defaults (from the global tier) remain valid as fallbacks for callers
        # that bypass profiles entirely. We read the ones that exist in kwargs
        # with their historical defaults.
        super().__init__(BindingName, **kwargs)
        self.config = kwargs

        # Best-effort: install optional runtime deps that were missing at import
        # time so generation/pull still work later in this process. Failure here
        # must never abort construction of a maintenance-capable binding.
        if _OPTIONAL_IMPORT_ERRORS:
            _ensure_optional_dependencies()

        def _clean(val, parse_fn=None):
            if val is None:
                return None
            if isinstance(val, str) and val.strip().lower() in ("null", "none", ""):
                return None
            if parse_fn:
                try:
                    return parse_fn(val)
                except Exception:
                    return None
            return val

        # ── Network / server config ───────────────────────────────────────────
        self.host = kwargs.get("host", "localhost")
        self.port: Optional[int] = _clean(kwargs.get("port"), int)

        # ── Model config ──────────────────────────────────────────────────────
        self.model_name: Optional[str] = _clean(kwargs.get("model_name", "")) or None

        val_ctx = to_int(kwargs.get("ctx_size"), None)
        self.n_ctx: int|None = val_ctx

        val_layers = _clean(kwargs.get("n_gpu_layers"), int)
        val_layers = to_int(kwargs.get("n_gpu_layers"), None)
        self.n_gpu_layers: int = val_layers if val_layers is not None else -1

        self.n_threads: Optional[int] = to_int(kwargs.get("n_threads"), None)

        val_parallel = to_int(kwargs.get("n_parallel"), None)
        self.n_parallel: int = val_parallel if val_parallel is not None else 1

        val_batch = to_int(kwargs.get("batch_size"), None)
        self.batch_size: int = val_batch if val_batch is not None else 512

        val_flash = _clean(kwargs.get("flash_attn"))
        self.flash_attn: bool = _convert_to_bool(val_flash) if val_flash is not None else False

        # NOTE: _clean() returns the raw string for no-parser values, and
        # bool("false") is True — so string booleans MUST go through
        # _convert_to_bool (or a "false" profile value would enable the flag).
        val_mmap = _clean(kwargs.get("mmap"))
        self.mmap: bool = _convert_to_bool(val_mmap) if val_mmap is not None else True

        val_mlock = _clean(kwargs.get("mlock"))
        self.mlock: bool = _convert_to_bool(val_mlock) if val_mlock is not None else False

        val_multi = _clean(kwargs.get("multimodal"))
        self.multimodal: bool = _convert_to_bool(val_multi) if val_multi is not None else True


        # Reasoning mode defaults come from the per-profile declaration now;
        # callers on the legacy binding-tier path get the same fallbacks.
        self.reasoning = kwargs.get("reasoning", "off")
        self.reasoning_budget: int = to_int(kwargs.get("reasoning_budget"), 0)


        self.rope_scale: Optional[float] = _clean(kwargs.get("rope_scale"), float)
        self.rope_freq_base: Optional[float] = _clean(kwargs.get("rope_freq_base"), float)
        self.rope_freq_scale: Optional[float] = _clean(kwargs.get("rope_freq_scale"), float)
        self.tensor_split: Optional[str] = _clean(kwargs.get("tensor_split"))  # "0.5,0.5" …
        self.main_gpu: Optional[int] = to_int(kwargs.get("main_gpu"), None)
        self.cache_type_k: Optional[str] = _clean(kwargs.get("cache_type_k"))  # "f16", "q8_0" …
        self.cache_type_v: Optional[str] = _clean(kwargs.get("cache_type_v"))

        # Track which launch knobs the caller explicitly supplied so the
        # capability-aware zoo config can fill in the rest without ever
        # overriding a deliberate user choice.
        self._explicit_launch: set = {
            k for k, attr in (
                ("ctx_size", "n_ctx"),
                ("n_gpu_layers", "n_gpu_layers"),
                ("flash_attn", "flash_attn"),
                ("cache_type_k", "cache_type_k"),
                ("cache_type_v", "cache_type_v"),
                ("n_parallel", "n_parallel"),
            )
            if getattr(self, attr, None) not in (None, "", False)
            and not (k == "n_gpu_layers" and getattr(self, attr, None) == -1
                     and kwargs.get("n_gpu_layers") is None)
        }

        # ── Capacity / lifecycle ──────────────────────────────────────────────
        self.max_active_models: int = to_int(kwargs.get("max_active_models"), 1)
        self.idle_timeout: float = to_float(kwargs.get("idle_timeout"), -1.0)  # seconds; -1 = disabled
        self.server_log_depth: int = to_int(kwargs.get("server_log_depth"), 500)

        # ── Paths ─────────────────────────────────────────────────────────────
        self.binding_dir = Path(__file__).parent
        raw_binaries_path = kwargs.get("binaries_path") or "data/bin/llm/llama_cpp_server"
        self.bin_dir = self.resolve_system_path(raw_binaries_path)

        raw_models_path = kwargs.get("models_path") or "data/models/llama_cpp_models"
        self.models_dir = self.resolve_system_path(raw_models_path)
        self.mm_registry_path = self.models_dir / "multimodal_bindings.yaml"

        # Registry directory – one JSON per running model
        self.servers_dir = self.models_dir / "servers"
        self.servers_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True, exist_ok=True)

        # Global file-lock (prevents port races across processes)
        self.global_lock_path = self.models_dir / "global_server_manager.lock"

        # ── Background watchdog (idle timeout) ───────────────────────────────
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_stop = threading.Event()
        if self.idle_timeout > 0:
            self._start_watchdog()

        # ── Auto-install llama.cpp if missing ────────────────────────────────
        # A missing/uninstallable binary must NOT abort construction: doing so
        # makes the binding instance None, which in turn makes every binding
        # command (including 'update') unreachable through the admin API
        # ("Command 'update' not supported"). We degrade gracefully and let the
        # caller invoke install_llama_cpp()/update() to recover.
        if not self._get_server_executable().exists():
            ASCIIColors.warning("llama.cpp binary not found. Attempting auto-install …")
            install_result = self.install_llama_cpp()
            if not install_result.get("status", False):
                self._last_error = install_result.get("message", "Unknown error")
                ASCIIColors.error(
                    f"llama.cpp binary is unavailable: {self._last_error}. "
                    f"The binding is usable for maintenance commands such as "
                    f"'update'; run it once the issue is resolved. Target "
                    f"directory: {self.bin_dir}"
                )

        # ── Vision capability detection ──────────────────────────────────────
        # A vision flag may already be injected by the calling profile
        # (lollms_core._instantiate_binding_from_profile ORs it in AFTER the
        # constructor). Never let a failed mmproj probe erase that declaration.
        self.vision_enabled = bool(getattr(self, "vision_enabled", False))
        if self.model_name:
            model_p = self.models_dir / self.model_name
            if model_p.exists() and self._find_mmproj(model_p) is not None:
                self.vision_enabled = True

        #  Auto-load model if provided at construction time 
        if self.model_name:
            self.load_model(self.model_name)

        atexit.register(self.cleanup_orphans_if_needed)

    # ──────────────────────────────────────────────────────────────────────────
    # Binary / install helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_server_executable(self) -> Path:
        if platform.system() == "Windows":
            return self.bin_dir / "llama-server.exe"
        return self.bin_dir / "llama-server"

    def detect_hardware(self) -> str:
        """Returns 'cuda', 'macos', or 'cpu'."""
        if platform.system() == "Darwin":
            return "macos"
        try:
            subprocess.check_call(
                ["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return "cuda"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _cuda_toolkit_available() -> bool:
        """True only when the CUDA *compiler* (``nvcc``) is usable.

        Having ``nvidia-smi`` (a GPU driver) is **not** enough to build
        llama.cpp with ``-DGGML_CUDA=ON``: CMake then runs ``enable_language(CUDA)``
        and fails hard with ``CMAKE_CUDA_COMPILER-NOTFOUND`` when the toolkit is
        missing. We therefore require ``nvcc`` on PATH (or ``$CUDA_HOME``).
        """
        if shutil.which("nvcc"):
            return True
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home:
            candidate = Path(cuda_home) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            if candidate.exists():
                return True
        return False

    @staticmethod
    def _locate_server_binary(root: Path) -> Optional[Path]:
        """Finds the ``llama-server`` executable beneath *root* (recursive)."""
        target_names = {"llama-server", "llama-server.exe", "server", "server.exe"}
        # Exact-name match wins over fuzzy matches.
        exact: Optional[Path] = None
        fuzzy: Optional[Path] = None
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            name_lower = path.name.lower()
            if name_lower in target_names:
                # Prefer the canonical llama-server name.
                if name_lower.startswith("llama-server") and exact is None:
                    exact = path
                elif exact is None:
                    exact = path
            elif fuzzy is None and "llama" in name_lower and "server" in name_lower:
                fuzzy = path
        return exact or fuzzy

    def _download_to(
        self,
        url: str,
        dest_file: Path,
        progress_callback: Optional[Callable[[dict], None]] = None,
        stage_label: str = "",
    ) -> None:
        """Streams *url* to *dest_file* with a progress bar and size validation.

        ``tqdm`` is optional: when it is unavailable the download proceeds
        silently so the ``update`` command keeps working on minimal installs.

        When *progress_callback* is given, a progress dict
        ``{"status": "running", "message": ..., "completed": bytes_done,
        "total": total_bytes}`` is emitted (throttled to ~0.25 s / 1 %) so a
        UI can render a live progress bar.
        """
        ASCIIColors.info(f"Downloading {dest_file.name} …")
        label = stage_label or dest_file.name

        def _emit(completed: int, total: int, final: bool = False) -> None:
            if not progress_callback:
                return
            pct = int((completed / total) * 100) if total else 0
            try:
                progress_callback({
                    "status": "running",
                    "message": f"Downloading {label}… {pct}%",
                    "completed": completed,
                    "total": total if total else (completed if final else 0),
                })
            except Exception:
                pass

        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            last_emit_t = 0.0
            last_pct = -1
            _emit(0, total)
            with open(dest_file, "wb") as f:
                if tqdm is not None:
                    bar = tqdm(
                        total=total, unit="B", unit_scale=True, desc=dest_file.name
                    )
                else:
                    bar = None
                try:
                    for chunk in r.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if bar is not None:
                            bar.update(len(chunk))
                        if progress_callback:
                            now = time.monotonic()
                            pct = int((downloaded / total) * 100) if total else 0
                            if now - last_emit_t >= 0.25 or pct != last_pct:
                                last_emit_t = now
                                last_pct = pct
                                _emit(downloaded, total)
                finally:
                    if bar is not None:
                        bar.close()
        written = dest_file.stat().st_size
        if written == 0:
            raise RuntimeError(f"Downloaded archive is empty: {dest_file.name}")
        if total and written != total:
            raise RuntimeError(
                f"Incomplete download for {dest_file.name} "
                f"({written}/{total} bytes)."
            )
        _emit(written, total, final=True)

    @staticmethod
    def _extract_archive(archive: Path, target_dir: Path) -> List[str]:
        """Extracts a ``.zip`` / ``.tar.gz`` archive into *target_dir*."""
        target_dir.mkdir(parents=True, exist_ok=True)
        if archive.name.lower().endswith(".zip"):
            with zipfile.ZipFile(archive, "r") as z:
                z.extractall(target_dir)
                return z.namelist()
        if archive.name.lower().endswith((".tar.gz", ".tgz")):
            with tarfile.open(archive, "r:gz") as t:
                t.extractall(target_dir)
                return t.getnames()
        raise RuntimeError(f"Unsupported archive format: {archive.name}")

    @staticmethod
    def _get_host_glibc_version() -> Optional[tuple]:
        """Return the host glibc ``(major, minor)`` on Linux, or None if unknown.

        Modern llama.cpp Linux builds are produced on Ubuntu 24.04+ and require
        GLIBC >= 2.38. On older distros those binaries fail to load with
        ``version `GLIBC_2.38' not found``. Knowing the host glibc lets us fail
        fast with an actionable message instead of installing a dead binary.
        """
        if platform.system() != "Linux":
            return None
        try:
            out = subprocess.run(
                ["ldd", "--version"],
                capture_output=True, text=True, timeout=10,
            )
            text = (out.stdout or "") + (out.stderr or "")
            import re as _re

            m = _re.search(r"(\d+)\.(\d+)", text)
            if m:
                return (int(m.group(1)), int(m.group(2)))
        except Exception:
            pass
        return None

    def _validate_binary_runs(self, binary: Path) -> Tuple[bool, str]:
        """Run ``<binary> --version`` (or ``--help``) and report whether it loads.

        Returns ``(ok, detail)``. A binary whose shared libraries cannot be
        resolved (e.g. a GLIBC mismatch, missing CUDA runtime) exits non-zero
        with a linker error on stderr; we detect that so we never promote a
        binary that cannot start.
        """
        for flag in ("--version", "--help", "-h"):
            try:
                proc = subprocess.run(
                    [str(binary), flag],
                    capture_output=True, text=True, timeout=30,
                )
            except Exception as e:
                return (False, f"failed to execute: {e}")
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            low = combined.lower()
            # Loader failures: GLIBC/GLIBCXX version not found, missing .so, etc.
            if any(
                tok in low
                for tok in (
                    "glibc_",
                    "glibcxx_",
                    "version `",
                    "error while loading shared libraries",
                    "cannot open shared object file",
                    "not found (required by",
                )
            ):
                return (False, combined.strip()[:1500])
            # A normal binary returns 0 (or 1 for --help on some builds) and
            # prints a banner/usage. Accept anything that is not a loader error.
            if proc.returncode in (0, 1):
                return (True, combined.strip()[:500])
        return (False, "binary did not respond to --version/--help")

    def _install_into(
        self,
        staging_dir: Path,
        assets: List[Dict[str, Any]],
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> None:
        """Downloads, extracts and validates the release into *staging_dir*.

        Raises on any failure so the caller can keep the existing installation.
        """
        def _stage(msg: str, completed: int = 0, total: int = 100) -> None:
            if progress_callback:
                try:
                    progress_callback({"status": "running", "message": msg, "completed": completed, "total": total})
                except Exception:
                    pass

        asset = _select_llama_asset(
            assets,
            system=platform.system(),
            machine=platform.machine(),
            hardware=self.detect_hardware(),
        )
        if asset is None:
            available = [a.get("name", "") for a in assets][:15]
            raise RuntimeError(
                f"No suitable llama.cpp binary found for "
                f"{platform.system()}/{platform.machine()} "
                f"(hardware={self.detect_hardware()}). "
                f"Available assets: {available}"
            )

        filename = asset["name"]
        archive_path = staging_dir / filename
        try:
            _stage(f"Downloading {filename}…", 0, 100)
            self._download_to(asset["browser_download_url"], archive_path, progress_callback=progress_callback, stage_label=filename)
            _stage(f"Extracting {filename}…", 100, 100)
            self._extract_archive(archive_path, staging_dir)
        finally:
            archive_path.unlink(missing_ok=True)

        # Fetch auxiliary runtime packs (CUDA DLLs on Windows) for the server to start.
        for pack_url in _collect_runtime_pack_urls(assets, platform.system()):
            pack_name = pack_url.rsplit("/", 1)[-1] or "runtime-pack.zip"
            pack_path = staging_dir / pack_name
            try:
                _stage(f"Downloading runtime pack {pack_name}…", 0, 100)
                self._download_to(pack_url, pack_path, progress_callback=progress_callback, stage_label=pack_name)
                _stage(f"Extracting runtime pack {pack_name}…", 100, 100)
                self._extract_archive(pack_path, staging_dir)
            except Exception as exc:
                ASCIIColors.warning(f"Optional runtime pack '{pack_name}' skipped: {exc}")
            finally:
                pack_path.unlink(missing_ok=True)

        binary = self._locate_server_binary(staging_dir)
        if binary is None:
            raise RuntimeError(
                f"Could not locate the llama-server binary inside the extracted "
                f"'{filename}' bundle."
            )

        # Flatten the binary's own directory into the staging root so runtime
        # libraries (ggml.dll, ggml-cuda.dll, libggml.so, …) sit next to the
        # executable. Without this the server cannot resolve its dependencies.
        binary_dir = binary.parent
        for sibling in binary_dir.iterdir():
            if sibling == binary:
                continue
            destination = staging_dir / sibling.name
            if sibling.is_dir():
                if not destination.exists():
                    shutil.copytree(sibling, destination)
            elif not destination.exists():
                shutil.copy2(sibling, destination)

        # Normalise the canonical executable name inside staging.
        canonical = self._get_server_executable().name
        normalised = staging_dir / canonical
        if binary != normalised:
            shutil.move(str(binary), str(normalised))

        # Runtime validation: refuse to stage a binary that cannot actually
        # start on this host (e.g. a GLIBC/GLIBCXX or missing-runtime mismatch).
        # This is what prevents an "update" from installing a dead binary over
        # a working one.
        _stage(f"Validating {canonical}…", 100, 100)
        ok, detail = self._validate_binary_runs(normalised)
        if not ok:
            glibc = self._get_host_glibc_version()
            hint = ""
            if glibc:
                gv = f"{glibc[0]}.{glibc[1]}"
                if glibc < (2, 38):
                    hint = (
                        f" Your system glibc is {gv}; the latest llama.cpp builds "
                        f"require GLIBC >= 2.38. Build llama.cpp from source, use the "
                        f"official Docker image, or upgrade the OS to a distro with "
                        f"glibc >= 2.38."
                    )
                else:
                    hint = f" (host glibc {gv})."
            raise RuntimeError(
                f"The downloaded '{canonical}' binary failed to start on this "
                f"system.{hint} Loader output: {detail}"
            )

    def install_llama_cpp(
        self,
        force: bool = False,
        request_input: Optional[Callable[..., Optional[dict]]] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> dict:
        """Downloads and installs the latest llama.cpp server binaries.

        The install is atomic: the release is downloaded and extracted into a
        temporary staging directory and only promoted into ``bin_dir`` once a
        valid ``llama-server`` executable is confirmed. A failed download or an
        unmatched release therefore never destroys an existing working binary.

        Args:
            force: If True, re-downloads even when a binary is already present.

        Returns:
            dict: {"status": bool, "message": str}
        """
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        exe = self._get_server_executable()
        if not force and exe.exists():
            ASCIIColors.info(f"Binary already exists at {exe}. Use force=True to update.")
            return {
                "status": True,
                "message": "llama.cpp already installed. Use force=True to update.",
            }

        staging_dir = self.bin_dir / f".staging_{int(time.time() * 1000)}"
        try:
            ASCIIColors.info("Fetching latest llama.cpp release …")
            resp = requests.get(
                "https://api.github.com/repos/ggerganov/llama.cpp/releases/latest",
                headers={"Accept": "application/vnd.github+json"},
                timeout=30,
            )
            resp.raise_for_status()
            if progress_callback:
                try:
                    progress_callback({"status": "running", "message": "Resolving latest llama.cpp release…", "completed": 0, "total": 100})
                except Exception:
                    pass
            assets = resp.json().get("assets", [])
            # Newer llama.cpp tags can be source-only (only ``nightly-tag.txt``)
            # or ship archives without a runtime bundle. Fall back to the most
            # recent release that actually contains a ``bin-*`` runtime archive.
            has_runtime_bundle = any(
                "bin-" in a.get("name", "").lower()
                and a.get("name", "").lower().endswith((".zip", ".tar.gz"))
                for a in assets
            )
            if not has_runtime_bundle:
                ASCIIColors.info(
                    "Latest llama.cpp release has no runtime bundle; "
                    "searching recent releases …"
                )
                fallback = self._fetch_latest_build_assets()
                if fallback:
                    assets = fallback

            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._install_into(staging_dir, assets, progress_callback=progress_callback)
            except RuntimeError as install_err:
                # On Linux, when the prebuilt binary cannot start because the
                # host glibc/glibc++ is older than what the official builds
                # require (e.g. GLIBC 2.38 on Ubuntu 24.04-built archives),
                # there is no compatible prebuilt to fall back to — every
                # modern release is Ubuntu-24.04+. Build from source instead so
                # 'update' works unattended on older distros.
                msg = str(install_err)
                glibc = self._get_host_glibc_version()
                needs_build = platform.system() == "Linux" and (
                    "failed to start" in msg or "GLIBC" in msg or "GLIBCXX" in msg
                    or (glibc is not None and glibc < (2, 38))
                )
                if not needs_build:
                    raise
                shutil.rmtree(staging_dir, ignore_errors=True)

                # Ask the user before spending time/CPU on a source build when an
                # interactive channel exists (web command task / CLI wizard).
                # Non-interactive callers (no request_input) keep the safe
                # automatic fallback so 'update' still self-heals unattended.
                should_build = True
                if callable(request_input):
                    try:
                        answer = request_input(
                            {
                                "title": "Rebuild llama.cpp from source?",
                                "message": (
                                    "The downloaded prebuilt llama-server cannot run on this "
                                    "host (it requires a newer glibc than you have). "
                                    f"Details: {msg[:300]}\n\n"
                                    "Do you want me to build llama.cpp from source locally "
                                    "instead? This needs 'cmake' and a C++ toolchain and can "
                                    "take several minutes."
                                ),
                                "fields": [
                                    {
                                        "name": "build_from_source",
                                        "label": "Build from source now",
                                        "type": "bool",
                                        "default": True,
                                        "required": False,
                                    }
                                ],
                            }
                        )
                    except Exception as ask_err:
                        ASCIIColors.warning(
                            f"Could not prompt for rebuild confirmation ({ask_err}); "
                            "falling back to automatic source build."
                        )
                        answer = None
                    if answer is not None:
                        should_build = bool(answer.get("build_from_source", True))

                if not should_build:
                    return {
                        "status": False,
                        "message": (
                            "Prebuilt llama.cpp binary is incompatible with this host "
                            f"({msg[:200]}). The user declined the source build. "
                            "Install cmake + a C++ toolchain and run build_from_source, "
                            "or use the official Docker image."
                        ),
                    }

                ASCIIColors.warning(
                    "Prebuilt llama.cpp binary is incompatible with this host "
                    f"({msg[:200]}). Building from source?"
                )
                source_result = self.build_from_source(progress_callback=progress_callback)
                if source_result.get("status"):
                    return {
                        "status": True,
                        "message": "llama.cpp built from source and installed (prebuilt was incompatible with host glibc).",
                    }
                return {
                    "status": False,
                    "message": (
                        f"Prebuilt binary incompatible with host ({msg[:300]}); "
                        f"source build also failed: {source_result.get('message')}"
                    ),
                }

            if progress_callback:
                try:
                    progress_callback({"status": "running", "message": "Installing binaries…", "completed": 100, "total": 100})
                except Exception:
                    pass
            self._promote_staging(staging_dir)
            if progress_callback:
                try:
                    progress_callback({"status": "success", "message": "llama.cpp updated successfully.", "completed": 100, "total": 100})
                except Exception:
                    pass

            ASCIIColors.success("llama.cpp installed successfully.")
            return {"status": True, "message": "llama.cpp updated successfully."}
        except Exception as e:
            trace_exception(e)
            error_msg = f"Failed to install llama.cpp: {e}"
            ASCIIColors.error(error_msg)
            return {"status": False, "message": error_msg}
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def _promote_staging(self, staging_dir: Path) -> None:
        """Copies a validated staging tree into ``bin_dir`` and marks it executable.

        Shared by :meth:`install_llama_cpp` and :meth:`install_binary_version`
        so the atomic-promotion semantics are identical everywhere.
        """
        for item in staging_dir.iterdir():
            destination = self.bin_dir / item.name
            if item.is_dir():
                if destination.exists():
                    shutil.rmtree(destination, ignore_errors=True)
                shutil.copytree(item, destination)
            else:
                if destination.exists():
                    destination.unlink()
                shutil.copy2(item, destination)

        installed = self._get_server_executable()
        if not installed.exists():
            raise RuntimeError(
                f"'llama-server' missing from {self.bin_dir} after promotion."
            )
        if platform.system() != "Windows":
            os.chmod(installed, 0o755)

    # ──────────────────────────────────────────────────────────────────────────
    # Version listing / installation
    # ──────────────────────────────────────────────────────────────────────────

    # llama.cpp lives under two orgs over time; try both so listing keeps
    # working across the rename.
    _RELEASE_REPOS = ("ggml-org/llama.cpp", "ggerganov/llama.cpp")

    @classmethod
    def _github_releases(cls, per_page: int = 30) -> List[Dict[str, Any]]:
        """Returns recent llama.cpp release objects (newest first).

        Tries each known repository org and returns the first non-empty list.
        Returns an empty list on any network/API failure.
        """
        last_error: Optional[Exception] = None
        for repo in cls._RELEASE_REPOS:
            try:
                resp = requests.get(
                    f"https://api.github.com/repos/{repo}/releases",
                    params={"per_page": per_page},
                    headers={"Accept": "application/vnd.github+json"},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list) and data:
                    return data
            except Exception as exc:  # pragma: no cover - network
                last_error = exc
        if last_error is not None:
            ASCIIColors.warning(f"Could not enumerate llama.cpp releases: {last_error}")
        return []

    def _list_installed_version(self) -> Optional[str]:
        """Best-effort: read the tag of the currently installed build.

        llama.cpp release bundles ship a ``build-info.txt`` (or ``version``)
        next to the binary. When absent we fall back to running
        ``llama-server --version`` and scraping a ``b<number>``/tag token.
        """
        for candidate in ("build-info.txt", "version", "VERSION"):
            marker = self.bin_dir / candidate
            if marker.exists():
                try:
                    text = marker.read_text(encoding="utf-8", errors="ignore").strip()
                    if text:
                        return text.splitlines()[0].strip()[:120]
                except Exception:
                    pass
        exe = self._get_server_executable()
        if exe.exists():
            try:
                out = subprocess.run(
                    [str(exe), "--version"],
                    capture_output=True, text=True, timeout=15,
                ).stdout or ""
                out = out.strip().splitlines()[0] if out.strip() else ""
                if out:
                    return out[:120]
            except Exception:
                pass
        return None

    def list_binary_versions(self) -> dict:
        """Command entry: lists available llama.cpp binary releases.

        Returns a payload describing recent llama.cpp release tags, whether each
        ships a runtime ``bin-*`` bundle, which one the automatic selector would
        pick for this host, and which tag appears installed right now.
        """
        try:
            releases = self._github_releases(per_page=30)
            if not releases:
                return {
                    "status": False,
                    "message": "Could not fetch llama.cpp releases from GitHub.",
                    "versions": [],
                }

            system = platform.system()
            machine = platform.machine()
            hardware = self.detect_hardware()

            versions: List[Dict[str, Any]] = []
            recommended_tag: Optional[str] = None
            for release in releases:
                assets = release.get("assets", [])
                has_bundle = any(
                    "bin-" in a.get("name", "").lower()
                    and a.get("name", "").lower().endswith((".zip", ".tar.gz"))
                    for a in assets
                )
                tag = release.get("tag_name") or release.get("name") or "?"
                matches_host = False
                if has_bundle:
                    matches_host = _select_llama_asset(assets, system, machine, hardware) is not None
                if matches_host and recommended_tag is None:
                    recommended_tag = tag
                versions.append(
                    {
                        "tag": tag,
                        "name": release.get("name") or tag,
                        "published_at": release.get("published_at"),
                        "prerelease": bool(release.get("prerelease")),
                        "has_bundle": has_bundle,
                        "compatible": matches_host,
                        "assets_count": len(assets),
                    }
                )

            installed = self._list_installed_version()
            build_versions = [v["tag"] for v in versions if v["has_bundle"]]
            message = (
                f"Found {len(build_versions)} release(s) with binary bundles. "
                f"Recommended for this host: {recommended_tag or 'none'}."
            )
            return {
                "status": True,
                "message": message,
                "installed": installed,
                "recommended": recommended_tag,
                "versions": versions,
            }
        except Exception as e:  # pragma: no cover - defensive
            trace_exception(e)
            return {"status": False, "message": f"Failed to list versions: {e}", "versions": []}

    def install_binary_version(
        self,
        version: Optional[str] = None,
        request_input: Optional[Callable[..., Optional[dict]]] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> dict:
        """Command entry: installs a *specific* llama.cpp release tag.

        Args:
            version: A release tag such as ``b6000``. When blank and an
                interactive channel is available, the user picks from a
                dropdown of recent releases that ship binaries.
            request_input: Injected prompt hook (web/CLI) for version selection
                and the from-source fallback confirmation.
        """
        try:
            # Interactive version selection when none was supplied.
            if (not version or not str(version).strip()) and callable(request_input):
                listing = self.list_binary_versions()
                build_versions = [
                    v["tag"] for v in listing.get("versions", []) if v.get("has_bundle")
                ]
                if not build_versions:
                    return {
                        "status": False,
                        "message": "No llama.cpp releases with binary bundles were found.",
                    }
                answer = request_input(
                    {
                        "title": "Install a specific llama.cpp version",
                        "message": (
                            "Pick a release tag to install. The one marked "
                            f"recommended ({listing.get('recommended')}) matches this host best."
                        ),
                        "fields": [
                            {
                                "name": "version",
                                "label": "llama.cpp release",
                                "type": "select",
                                "options": build_versions,
                                "default": listing.get("recommended") or build_versions[0],
                                "required": True,
                                "help": f"{len(build_versions)} releases with binaries available.",
                            }
                        ],
                    }
                )
                if not answer:
                    return {"status": False, "message": "Version selection cancelled."}
                version = answer.get("version")

            if not version or not str(version).strip():
                return {"status": False, "message": "No version specified."}
            version = str(version).strip()

            ASCIIColors.info(f"Installing llama.cpp release '{version}'...")

            # Stop running servers so files are not locked during promotion.
            for rf in list(self.servers_dir.glob("*.json")):
                try:
                    with open(rf, "r") as f:
                        info = json.load(f)
                    self._kill_server(info.get("model_name", rf.stem), info)
                except Exception as e:
                    ASCIIColors.warning(f"Could not stop server from {rf.name}: {e}")
            self.model_name = None

            # Fetch the requested release by tag.
            assets: List[Dict[str, Any]] = []
            for repo in self._RELEASE_REPOS:
                try:
                    resp = requests.get(
                        f"https://api.github.com/repos/{repo}/releases/tags/{version}",
                        headers={"Accept": "application/vnd.github+json"},
                        timeout=30,
                    )
                    if resp.status_code == 404:
                        continue
                    resp.raise_for_status()
                    assets = resp.json().get("assets", [])
                    if assets:
                        break
                except Exception as exc:
                    ASCIIColors.warning(f"Release lookup failed for {repo}/{version}: {exc}")

            if not assets:
                return {
                    "status": False,
                    "message": f"Could not find release '{version}' (or it has no assets).",
                }

            self.bin_dir.mkdir(parents=True, exist_ok=True)
            staging_dir = self.bin_dir / f".staging_{int(time.time() * 1000)}"
            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._install_into(staging_dir, assets, progress_callback=progress_callback)
            except RuntimeError as install_err:
                msg = str(install_err)
                shutil.rmtree(staging_dir, ignore_errors=True)
                needs_build = platform.system() == "Linux" and (
                    "failed to start" in msg or "GLIBC" in msg or "GLIBCXX" in msg
                )
                if not needs_build:
                    raise
                should_build = True
                if callable(request_input):
                    answer = request_input(
                        {
                            "title": "Rebuild llama.cpp from source?",
                            "message": (
                                f"Release '{version}' cannot run on this host "
                                f"(requires a newer glibc). Details: {msg[:300]}\n\n"
                                "Build this version from source locally instead?"
                            ),
                            "fields": [
                                {
                                    "name": "build_from_source",
                                    "label": "Build from source now",
                                    "type": "bool",
                                    "default": True,
                                    "required": False,
                                }
                            ],
                        }
                    )
                    if answer is not None:
                        should_build = bool(answer.get("build_from_source", True))
                if not should_build:
                    return {
                        "status": False,
                        "message": (
                            f"Release '{version}' is incompatible with this host "
                            f"({msg[:200]}); the user declined the source build."
                        ),
                    }
                return self.build_from_source(progress_callback=progress_callback)

            self._promote_staging(staging_dir)
            shutil.rmtree(staging_dir, ignore_errors=True)
            return {
                "status": True,
                "message": f"Installed llama.cpp release '{version}' successfully.",
            }
        except Exception as e:  # pragma: no cover - defensive
            trace_exception(e)
            return {"status": False, "message": f"Failed to install '{version}': {e}"}

    @staticmethod
    def _fetch_latest_build_assets() -> List[Dict[str, Any]]:
        """Returns the newest release assets that contain runtime bundles.

        Some llama.cpp tags are source-only (only ``nightly-tag.txt``). This
        scans recent releases and returns the first set that includes at least
        one ``bin-*`` runtime archive.
        """
        try:
            resp = requests.get(
                "https://api.github.com/repos/ggerganov/llama.cpp/releases",
                params={"per_page": 30},
                headers={"Accept": "application/vnd.github+json"},
                timeout=30,
            )
            resp.raise_for_status()
            for release in resp.json():
                assets = release.get("assets", [])
                if any("bin-" in a.get("name", "").lower() for a in assets):
                    ASCIIColors.info(
                        f"Using build release '{release.get('tag_name')}'."
                    )
                    return assets
        except Exception as exc:
            ASCIIColors.warning(f"Could not enumerate llama.cpp builds: {exc}")
        return []

    def update(
        self,
        request_input: Optional[Callable[..., Optional[dict]]] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> dict:
        """Downloads and reinstalls the latest llama.cpp server binaries.

        Command entry point for the ``update`` command declared in
        ``description.yaml``. Running servers are stopped first, then the new
        release is installed atomically via :meth:`install_llama_cpp`. If the
        install fails, the previously installed binaries remain untouched.

        Returns:
            dict: {"status": bool, "message": str}
        """
        try:
            ASCIIColors.info("Starting llama.cpp update procedure...")
            if progress_callback:
                try:
                    progress_callback({"status": "running", "message": "Stopping running llama.cpp servers…", "completed": 0, "total": 100})
                except Exception:
                    pass

            # Stop every server managed by this binding so files are not locked.
            for rf in list(self.servers_dir.glob("*.json")):
                try:
                    with open(rf, "r") as f:
                        info = json.load(f)
                    self._kill_server(info.get("model_name", rf.stem), info)
                except Exception as e:
                    ASCIIColors.warning(f"Could not stop server from {rf.name}: {e}")
            self.model_name = None
            time.sleep(1)

            ASCIIColors.info("Downloading and installing latest llama.cpp binaries...")
            result = self.install_llama_cpp(force=True, request_input=request_input, progress_callback=progress_callback)

            if result.get("status", False):
                ASCIIColors.success("llama.cpp update completed successfully.")
                return {
                    "status": True,
                    "message": "llama.cpp binaries have been successfully updated.",
                }

            error_msg = result.get("message", "Unknown error during update")
            ASCIIColors.error(f"Update failed: {error_msg}")
            return {"status": False, "message": f"Update failed: {error_msg}"}
        except Exception as e:
            error_msg = f"Update procedure failed: {e}"
            ASCIIColors.error(error_msg)
            trace_exception(e)
            return {"status": False, "message": error_msg}

    # Alias so command dispatchers that map the command name to a
    # ``<name>_binaries`` / verb-suffixed attribute still resolve it.
    def update_binaries(
        self,
        request_input: Optional[Callable[..., Optional[dict]]] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> dict:
        """Alias of :meth:`update` for command dispatchers."""
        return self.update(request_input=request_input, progress_callback=progress_callback)

    # ──────────────────────────────────────────────────────────────────────────
    # Registry helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_registry_file(self, model_name: str) -> Path:
        safe = "".join(c for c in model_name if c.isalnum() or c in ("-", "_", "."))
        return self.servers_dir / f"{safe}.json"

    def _write_registry_atomic(self, model_name: str, data: dict):
        """Writes registry JSON atomically (temp file + rename)."""
        reg_file = self._get_registry_file(model_name)
        tmp = reg_file.with_suffix(".tmp")
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            tmp.replace(reg_file)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def get_server_pid(self, model_name: Optional[str] = None) -> Optional[int]:
        """OS PID of the live ``llama-server`` for *model_name* (default: active)."""
        name = model_name or self.model_name
        if not name:
            return None
        try:
            info = self._get_server_info(name)
            if isinstance(info, dict):
                pid = info.get("pid")
                if isinstance(pid, int) and pid > 0:
                    return pid
        except Exception:
            pass
        return None

    def _get_server_info(self, model_name: str) -> Optional[Dict]:
        """
        Reads the registry file for *model_name*.
        Returns the info dict if the server process is alive, else None (and cleans up).
        """
        reg_file = self._get_registry_file(model_name)
        if not reg_file.exists():
            return None
        try:
            with open(reg_file, "r") as f:
                info = json.load(f)
            if psutil.pid_exists(info["pid"]):
                try:
                    p = psutil.Process(info["pid"])
                    pname = p.name().lower()
                    if "llama" in pname or "server" in pname:
                        return info
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            ASCIIColors.warning(
                f"Stale registry for '{model_name}' (PID {info.get('pid')}). Removing."
            )
            reg_file.unlink(missing_ok=True)
        except Exception:
            reg_file.unlink(missing_ok=True)
        return None

    def _kill_server(self, model_name: str, info: Dict):
        """Terminates the server process and removes its registry entry."""
        pid = info.get("pid")
        ASCIIColors.info(f"Stopping server '{model_name}' (PID {pid}) …")
        if psutil is not None:
            try:
                p = psutil.Process(pid)
                p.terminate()
                p.wait(timeout=10)
            except psutil.NoSuchProcess:
                pass
            except psutil.TimeoutExpired:
                try:
                    p.kill()
                except Exception:
                    pass
            except Exception as e:
                ASCIIColors.error(f"Error killing PID {pid}: {e}")
        else:
            # psutil unavailable: fall back to a plain OS kill via subprocess.
            try:
                if platform.system() == "Windows":
                    subprocess.run(
                        ["taskkill", "/F", "/PID", str(pid)],
                        capture_output=True,
                        check=False,
                    )
                else:
                    os.kill(int(pid), 15)
            except Exception as e:
                ASCIIColors.error(f"Error killing PID {pid}: {e}")
        self._get_registry_file(model_name).unlink(missing_ok=True)

    def _ensure_capacity_locked(self):
        """
        Called while holding the global lock.
        Evicts the Least-Recently-Used model if the active-model cap is reached.
        """
        registry_files = list(self.servers_dir.glob("*.json"))
        valid: List[tuple] = []
        for rf in registry_files:
            try:
                with open(rf, "r") as f:
                    data = json.load(f)
                if psutil.pid_exists(data["pid"]):
                    valid.append((rf, data))
                else:
                    rf.unlink(missing_ok=True)
            except Exception:
                rf.unlink(missing_ok=True)

        if len(valid) >= self.max_active_models:
            valid.sort(key=lambda x: x[0].stat().st_mtime)
            oldest_file, oldest_info = valid[0]
            lru_name = oldest_info.get("model_name", "unknown")
            ASCIIColors.warning(
                f"Capacity ({self.max_active_models}) reached. Evicting LRU: '{lru_name}'"
            )
            self._kill_server(lru_name, oldest_info)

    # ──────────────────────────────────────────────────────────────────────────
    # Multimodal registry
    # ──────────────────────────────────────────────────────────────────────────

    def _load_mm_registry(self) -> Dict[str, str]:
        if not self.mm_registry_path.exists():
            return {}
        try:
            with open(self.mm_registry_path, "r") as f:
                registry: Dict[str, str] = yaml.safe_load(f) or {}
            # Self-heal: remove entries whose files no longer exist
            stale = [
                m
                for m, p in registry.items()
                if not (self.models_dir / m).exists()
                or not (self.models_dir / p).exists()
            ]
            if stale:
                for m in stale:
                    del registry[m]
                self._save_mm_registry(registry)
            return registry
        except Exception as e:
            ASCIIColors.error(f"Failed to load multimodal registry: {e}")
            return {}

    def _save_mm_registry(self, registry: Dict[str, str]):
        try:
            tmp = self.mm_registry_path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                yaml.dump(registry, f)
            tmp.replace(self.mm_registry_path)
        except Exception as e:
            ASCIIColors.error(f"Failed to save multimodal registry: {e}")

    def bind_multimodal_model(
        self,
        model_name: str = "",
        mmproj_name: str = "",
        request_input: Optional[Callable[..., Optional[dict]]] = None,
        **kwargs,
    ) -> dict:
        """Explicitly associates a GGUF model with a vision projector (.mmproj).

        If the model is currently running, the server will be automatically
        restarted to apply the new projector configuration.

        Interactive use
        ---------------
        When called from an interactive surface (the admin UI / command task),
        the backend injects ``request_input``. If ``model_name`` or
        ``mmproj_name`` is missing, this method then asks the user to pick from
        the models actually present in ``models_dir`` (and the available mmproj
        files) instead of failing with a bare error. This turns the command from
        a "type two exact filenames" chore into a couple of dropdowns.
        """
        want_model = not (model_name and str(model_name).strip())
        want_mmproj = not (mmproj_name and str(mmproj_name).strip())

        if (want_model or want_mmproj) and callable(request_input):
            available_models = []
            try:
                available_models = [m.get("model_name") for m in self.list_models() if m.get("model_name")]
            except Exception as e:
                trace_exception(e)
                ASCIIColors.warning(f"[bind_multimodal_model] list_models() failed: {e}")
            available_mmproj = []
            try:
                available_mmproj = [m.get("model_name") or m.get("name") for m in self.list_mmproj_models()]
                available_mmproj = [x for x in available_mmproj if x]
            except Exception as e:
                trace_exception(e)
                ASCIIColors.warning(f"[bind_multimodal_model] list_mmproj_models() failed: {e}")

            # A ``select`` with no options would render as an empty/disabled
            # dropdown in the UI, so fall back to a free-text field whenever the
            # list is empty. The user can always type a filename, and the help
            # text explains where files should live.
            def _field(name: str, label: str, options: List[str], empty_help: str) -> Dict[str, Any]:
                if options:
                    return {
                        "name": name,
                        "label": label,
                        "type": "select",
                        "options": options,
                        "required": True,
                        "help": f"{len(options)} found in the models folder.",
                    }
                return {
                    "name": name,
                    "label": label,
                    "type": "text",
                    "required": True,
                    "placeholder": "",
                    "help": empty_help,
                }

            fields = []
            if want_model:
                fields.append(
                    _field(
                        "model_name",
                        "Model to bind",
                        available_models,
                        f"No .gguf models found in {getattr(self, 'models_dir', 'the models folder')}. "
                        "Type the model filename exactly, or install a model first.",
                    )
                )
            if want_mmproj:
                fields.append(
                    _field(
                        "mmproj_name",
                        "Vision projector (mmproj)",
                        available_mmproj,
                        "No mmproj files found. Type the projector filename, place the "
                        ".mmproj.gguf next to the model, or use pull_model with mmproj_filename.",
                    )
                )

            answer = request_input(
                {
                    "title": "Bind a vision projector",
                    "message": "Select the model and the projector (mmproj) to associate.",
                    "fields": fields,
                }
            )
            if not answer:
                return {"status": False, "error": "No selection was provided."}
            if want_model:
                model_name = answer.get("model_name", model_name)
            if want_mmproj:
                mmproj_name = answer.get("mmproj_name", mmproj_name)

        if not model_name or not str(model_name).strip():
            return {"status": False, "error": "Model name is required. Please select or specify a valid model filename."}
        if not mmproj_name or not str(mmproj_name).strip():
            return {"status": False, "error": "Vision projector (mmproj) name is required. Please select or specify a valid mmproj filename."}

        model_name = Path(str(model_name).strip()).name
        mmproj_name = Path(str(mmproj_name).strip()).name

        # Validate files
        model_path = self.models_dir / model_name
        mmproj_path = self.models_dir / mmproj_name

        if not model_path.exists():
            return {"status": False, "error": f"Model '{model_name}' not found in {self.models_dir}."}
        if not mmproj_path.exists():
            return {"status": False, "error": f"Projector '{mmproj_name}' not found in {self.models_dir}."}
            
        registry = self._load_mm_registry()
        registry[model_name] = mmproj_name
        self._save_mm_registry(registry)
        self.vision_enabled = True
        ASCIIColors.success(f"Bound '{model_name}' ↔ '{mmproj_name}'")

        # Check if the model is currently running and restart it
        is_running = self._get_server_info(model_name) is not None
        was_active = (self.model_name == model_name)
        
        if is_running:
            ASCIIColors.info(f"Server for '{model_name}' is running. Restarting to apply projector...")
            
            # Kill the current server
            info = self._get_server_info(model_name)
            if info:
                self._kill_server(model_name, info)
                # Small delay to ensure port is released
                import time
                time.sleep(1)
            
            # Reload the model (this will spawn a new server with the --mmproj flag)
            try:
                self.load_model(model_name)
                msg = f"Server for '{model_name}' has been restarted successfully with projector '{mmproj_name}'."
                ASCIIColors.success(msg)
                return {"status": True, "message": msg}
            except Exception as e:
                ASCIIColors.error(f"Failed to restart server for '{model_name}': {e}")
                return {"status": False, "error": f"Binding successful, but restart failed: {e}"}
        
        return {"status": True, "message": f"Bound '{model_name}' with '{mmproj_name}'. Restart the server manually or load the model to apply changes."}

    def _find_mmproj(self, model_path: Path) -> Optional[Path]:
        """
        Locates the vision projector for *model_path* via (in order):
        1. Explicit registry entry.
        2. Naming-convention patterns next to the model.
        3. Fuzzy match only if the projector name contains the model's base name.

        Never returns a projector whose dimensions are likely incompatible.
        """
        if not self.multimodal:
            return None

        registry = self._load_mm_registry()
        if model_path.name in registry:
            proj = self.models_dir / registry[model_path.name]
            if proj.exists():
                return proj

        stem = model_path.stem
        # Strip quantization suffixes and common version tags to get the base model name
        clean = re.sub(r"[-\.]?(Q\d+_[A-Za-z0-9]+|IQ\d+_[A-Za-z0-9]+|f16|f32|bf16)$", "", stem, flags=re.IGNORECASE)
        clean = re.sub(r"[-\.]?v?\d+(\.\d+)*$", "", clean, flags=re.IGNORECASE).rstrip("-._")

        # Strict naming-convention candidates
        candidates = [
            f"{stem}.mmproj",
            f"{stem}-mmproj.gguf",
            f"{stem}.mmproj.gguf",
            f"{clean}.mmproj",
            f"{clean}-mmproj.gguf",
            f"{clean}.mmproj.gguf",
            f"mmproj-{stem}.gguf",
            f"mmproj-{clean}.gguf",
            "mmproj.gguf",
        ]
        for c in candidates:
            pot = model_path.parent / c
            if pot.exists():
                return pot

        # No fuzzy fallback. If no strict match is found, vision is disabled.
        # The user must explicitly bind a projector via bind_multimodal_model().
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # Server lifecycle
    # ──────────────────────────────────────────────────────────────────────────

    def _effective_launch_config(self, model_path: Path) -> Dict[str, Any]:
        """Merge the zoo's capability-adapted config for *model_path* with the
        caller's explicit launch overrides.

        Looks up the model file in the zoo catalog by basename. If found, the
        model's ``recommended_config`` is adapted to the detected hardware
        (VRAM/RAM tier) and returned; any knob the caller explicitly supplied on
        the binding/profile wins. Returns ``{}`` when the model is not in the
        zoo (callers then use their own attributes unchanged).
        """
        try:
            rows = self._build_flat_zoo_catalog()
            target = model_path.name
            match = next(
                (r for r in rows if r.get("filename") and Path(r["filename"]).name == target),
                None,
            )
            if match is None:
                return {}
            adapted = adapt_config_to_hardware(
                match.get("recommended_config"),
                size_gb=match.get("size_gb"),
                has_mmproj=bool(match.get("has_mmproj")),
            )
            for key in self._explicit_launch:
                attr = {
                    "ctx_size": "n_ctx",
                    "n_gpu_layers": "n_gpu_layers",
                    "flash_attn": "flash_attn",
                    "cache_type_k": "cache_type_k",
                    "cache_type_v": "cache_type_v",
                    "n_parallel": "n_parallel",
                }[key]
                adapted[key] = getattr(self, attr)
            return adapted
        except Exception as exc:  # pragma: no cover - defensive
            ASCIIColors.warning(
                f"[llama_cpp_server] Could not adapt zoo config for {model_path.name}: {exc}"
            )
            return {}

    def _build_server_cmd(self, model_path: Path, port: int) -> List[str]:
        """Constructs the full llama-server command line."""
        exe = self._get_server_executable()
        # Capability-aware launch values: prefer the zoo-adapted config, falling
        # back to the instance attributes when the model is not in the zoo.
        launch = self._effective_launch_config(model_path)
        eff_ctx = launch.get("ctx_size") if launch.get("ctx_size") is not None else self.n_ctx
        eff_layers = launch.get("n_gpu_layers") if launch.get("n_gpu_layers") is not None else self.n_gpu_layers
        eff_parallel = launch.get("n_parallel") if launch.get("n_parallel") is not None else self.n_parallel
        eff_flash = launch.get("flash_attn") if launch.get("flash_attn") is not None else self.flash_attn
        eff_cache_k = launch.get("cache_type_k") if launch.get("cache_type_k") is not None else self.cache_type_k
        eff_cache_v = launch.get("cache_type_v") if launch.get("cache_type_v") is not None else self.cache_type_v
        cmd: List[str] = [
            str(exe),
            "--model", str(model_path),
            "--host", self.host,
            "--port", str(port),           
            "--n-gpu-layers", str(eff_layers),
            "--parallel", str(eff_parallel),
            "--batch-size", str(self.batch_size),
            "--reasoning", _normalize_reasoning_mode(self.reasoning) or "off",
            "--embedding",          # always enable the /embedding endpoint
        ]
        if not _is_booleanish(self.reasoning_budget):
            budget = to_int(self.reasoning_budget, None)
            if budget is not None and budget > 0:
                cmd += ["--reasoning-budget", str(budget)]

        #conditional settings:
        if eff_ctx:
            cmd.append("--ctx-size")
            cmd.append(str(eff_ctx))
        if self.n_threads:
            cmd += ["--threads", str(self.n_threads)]
        if eff_flash:
            # The new llama-server binary requires a value: on, off, or auto
            cmd.append("--flash-attn")
            cmd.append("on")
        if not self.mmap:
            cmd.append("--no-mmap")
        if self.mlock:
            cmd.append("--mlock")
        if self.rope_scale is not None:
            cmd += ["--rope-scale", str(self.rope_scale)]
        if self.rope_freq_base is not None:
            cmd += ["--rope-freq-base", str(self.rope_freq_base)]
        if self.rope_freq_scale is not None:
            cmd += ["--rope-freq-scale", str(self.rope_freq_scale)]
        if self.tensor_split is not None:
            cmd += ["--tensor-split", self.tensor_split]
        if self.main_gpu is not None:
            cmd += ["--main-gpu", str(self.main_gpu)]
        if eff_cache_k is not None:
            cmd += ["--cache-type-k", eff_cache_k]
        if eff_cache_v is not None:
            cmd += ["--cache-type-v", eff_cache_v]

        # Extra capability-adapted flags (e.g. --no-mmproj-offload on tight VRAM).
        for extra in (launch.get("extra_args") or []):
            if extra and extra not in cmd:
                cmd.append(str(extra))

        mmproj = self._find_mmproj(model_path)
        if mmproj:
            if getattr(self, "debug", False):
                ASCIIColors.info(f"Vision projector detected: {mmproj.name}")
            cmd += ["--mmproj", str(mmproj)]
        # The command-line table is diagnostic noise: only show it when the
        # binding was created with ``debug=True`` (profile/binding-level).
        if getattr(self, "debug", False):
            headers = ["Option", "Value"]
            rows = []
            i=0
            while i <len(cmd):
                arg = cmd[i]
                if i == 0:
                    rows.append(["[bold]Executable[/bold]", os.path.basename(arg)[-20:]])
                elif isinstance(arg, str) and arg.startswith("--") and (i + 1 < len(cmd) and isinstance(cmd[i+1], str) and not cmd[i + 1].startswith("--")):
                    # This is an option with a value
                    rows.append(["[bold]"+str(arg[2:])+"[/bold]", str(cmd[i + 1][-20:])])
                    i += 1  # Skip the next one as it's consumed by this row
                else:
                    if isinstance(arg, str) and arg.startswith("--"):
                        rows.append(["[bold]"+str(arg[-20:])+"[/bold]", ""])
                    else:
                        rows.append(["[bold]"+str(arg[-20:])+"[/bold]", ""])
                i+=1

            # Print the returned string explicitly: ``ASCIIColors.table`` may be a
            # pure renderer (no side-effect print) when the CLI patches it.
            _cmd_table = ASCIIColors.table(*headers, rows=rows, title="llama-server Command", box="square")
            if _cmd_table:
                ASCIIColors.rich_print(_cmd_table)
        return cmd

    def _spawn_server_detached(self, model_name: str) -> tuple:
        """
        Spawns a detached llama-server process for *model_name*.
        Returns (pid, port, base_url).

        If the process fails, it captures stderr and logs it to a file
        and includes it in the exception message for debugging.
        """
        exe = self._get_server_executable()
        model_path = self.models_dir / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if model_path.stat().st_size == 0:
            raise RuntimeError(f"Model file is empty (corrupted download?): {model_path}")

        if self.port and self.port > 0:
            port = get_free_port(start_port=self.port, max_port=self.port + 50)
        else:
            port = get_free_port()
        cmd = self._build_server_cmd(model_path, port)
        base_url = f"http://{self.host}:{port}/v1"

        # Prepare a log file for stdout/stderr to capture crash reasons
        safe_name = "".join(c for c in model_name if c.isalnum() or c in ("-", "_", "."))
        log_file_path = self.servers_dir / f"{safe_name}_error.log"

        ASCIIColors.info(f"Spawning '{model_name}' on port {port} …")
        ASCIIColors.info(f"Command: {' '.join(cmd)}")
        ASCIIColors.info(f"Log file: {log_file_path}")

        # Open a single log file for both stdout and stderr to capture all output
        # Using CREATE_NO_WINDOW on Windows instead of DETACHED_PROCESS so that
        # the process still has a valid stdout/stderr handle that flushes reliably.
        log_f = open(log_file_path, "w", encoding="utf-8")
        popen_kwargs: Dict[str, Any] = {
            "stdout": log_f,
            "stderr": subprocess.STDOUT,  # Merge stderr into stdout stream
        }

        if platform.system() == "Windows":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True
            # On Linux/Unix, llama.cpp releases ship shared libraries (.so)
            # in the same directory as the binary. Ensure the dynamic linker
            # can find them by adding bin_dir to LD_LIBRARY_PATH.
            env = os.environ.copy()
            ld_path = env.get("LD_LIBRARY_PATH", "")
            bin_dir_str = str(self.bin_dir)
            if ld_path:
                env["LD_LIBRARY_PATH"] = f"{bin_dir_str}:{ld_path}"
            else:
                env["LD_LIBRARY_PATH"] = bin_dir_str
            popen_kwargs["env"] = env

        proc = subprocess.Popen(cmd, **popen_kwargs)

        # Give the process a moment to start and write any immediate errors
        time.sleep(0.5)

        # Wait up to 120 s for the health endpoint to respond
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                r = requests.get(f"http://{self.host}:{port}/health", timeout=1)
                if r.status_code in (200, 503):   # 503 = loading, still alive
                    if r.status_code == 200:
                        log_f.close()
                        return proc.pid, port, base_url
            except Exception:
                pass
            # Also accept /v1/models becoming available (older builds)
            try:
                r2 = requests.get(f"{base_url}/models", timeout=1)
                if r2.status_code == 200:
                    log_f.close()
                    return proc.pid, port, base_url
            except Exception:
                pass

            # Check if the process died
            if proc.poll() is not None:
                # Process exited. Ensure log is flushed, then read it.
                try:
                    log_f.flush()
                    os.fsync(log_f.fileno())
                except Exception:
                    pass
                log_f.close()

                error_msg = f"Server process for '{model_name}' exited early (code {proc.returncode})."

                if log_file_path.exists():
                    try:
                        with open(log_file_path, "r", encoding="utf-8") as f:
                            stderr_content = f.read()
                        if stderr_content.strip():
                            # Errors are usually at the END of the log, show the last 30 lines
                            all_lines = stderr_content.splitlines()
                            error_lines = all_lines[-30:]
                            error_details = "\n".join(error_lines)
                            ASCIIColors.error(f"Server log (last 30 lines):\n{error_details}")

                            if len(all_lines) > 30:
                                error_details = "\n".join(all_lines[-50:])
                                error_details += "\n... (truncated, see log file)"

                            error_msg += f"\n\nDetailed error output:\n{error_details}\n\nLog saved to: {log_file_path}"
                        else:
                            error_msg += f"\nNo output captured in log file: {log_file_path}"
                    except Exception as read_err:
                        error_msg += f"\nFailed to read error log: {read_err}"
                else:
                    error_msg += f"\nNo error log generated. Check permissions or model integrity."

                raise RuntimeError(error_msg)

            time.sleep(0.5)

        # Timeout reached
        proc.terminate()
        try:
            log_f.close()
        except Exception:
            pass

        raise TimeoutError(f"Server for '{model_name}' failed to become ready within 120 s.")

    # ── Local Resource Management Contract Implementation ─────────────────────

    def is_local(self) -> bool:
        return True

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        target = model_name or self.model_name
        if not target:
            return False
        info = self._get_server_info(target)
        if not info:
            return False
        try:
            r = requests.get(f"http://{self.host}:{info['port']}/health", timeout=1)
            return r.status_code == 200
        except Exception:
            return False

    def get_loaded_models(self) -> List[str]:
        loaded = []
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                with open(rf, "r") as f:
                    data = json.load(f)
                mname = data.get("model_name")
                if mname and self.is_model_loaded(mname):
                    loaded.append(mname)
            except Exception:
                pass
        return loaded

    def has_active_resources(self) -> bool:
        return bool(self.get_loaded_models())

    def load_model(self, model_name: str) -> bool:
        """
        Thread- and process-safe model loader.
        If the model is already running (in any process), updates the LRU timestamp
        and returns immediately. Otherwise evicts the LRU model if needed, then
        spawns a new server.
        """
        self.global_lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.global_lock_path))
        try:
            with lock.acquire(timeout=60):
                info = self._get_server_info(model_name)
                if info:
                    try:
                        self._get_registry_file(model_name).touch()
                    except Exception:
                        pass
                    self.model_name = model_name
                    self._last_error = None
                    # Refresh the mmproj probe on the already-running path too
                    # (OR-ed — never clobber a profile-declared vision flag).
                    try:
                        _mp = self.models_dir / model_name
                        if self._find_mmproj(_mp) is not None:
                            self.vision_enabled = True
                    except Exception:
                        pass
                    return True

                self._ensure_capacity_locked()
                pid, port, url = self._spawn_server_detached(model_name)
                self._write_registry_atomic(
                    model_name,
                    {
                        "model_name": model_name,
                        "pid": pid,
                        "port": port,
                        "url": url,
                        "started_at": time.time(),
                        "last_used": time.time(),
                    },
                )
                self.model_name = model_name
                self._last_error = None
                model_p = self.models_dir / model_name
                # OR-ed: a profile-declared vision flag survives a missing mmproj.
                if self._find_mmproj(model_p) is not None:
                    self.vision_enabled = True
                if getattr(self, "debug", False):
                    ASCIIColors.success(f"Model '{model_name}' loaded on port {port} (vision: {self.vision_enabled}).")
                return True
        except Exception as e:
            self._last_error = str(e)
            ASCIIColors.error(f"Failed to load model '{model_name}': {e}")
            trace_exception(e)
            return False

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        """Stops the server for *model_name* (or all running servers for this binding if None)."""
        target = model_name or self.model_name
        if not target:
            unloaded_any = False
            for rf in list(self.servers_dir.glob("*.json")):
                try:
                    with open(rf, "r") as f:
                        info = json.load(f)
                    mname = info.get("model_name", rf.stem)
                    self._kill_server(mname, info)
                    unloaded_any = True
                except Exception:
                    pass
            self.model_name = None
            return unloaded_any

        info = self._get_server_info(target)
        if info:
            self._kill_server(target, info)
            if target == self.model_name:
                self.model_name = None
            return True
        ASCIIColors.warning(f"No running server found for '{target}'.")
        return False

    # ──────────────────────────────────────────────────────────────────────────
    # Idle-timeout watchdog
    # ──────────────────────────────────────────────────────────────────────────

    def _start_watchdog(self):
        """Starts a daemon thread that unloads idle servers."""
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="llama-idle-watchdog"
        )
        self._watchdog_thread.start()
        ASCIIColors.info(
            f"Idle-timeout watchdog started (timeout={self.idle_timeout}s)."
        )

    def _watchdog_loop(self):
        check_interval = max(10.0, self.idle_timeout / 4)
        while not self._watchdog_stop.wait(timeout=check_interval):
            self._evict_idle_servers()

    def _evict_idle_servers(self):
        """Terminates any server whose registry mtime is older than idle_timeout."""
        now = time.time()
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                mtime = rf.stat().st_mtime
                if now - mtime > self.idle_timeout:
                    with open(rf, "r") as f:
                        info = json.load(f)
                    mname = info.get("model_name", rf.stem)
                    ASCIIColors.info(
                        f"Idle timeout: evicting '{mname}' "
                        f"(idle {now - mtime:.0f}s > {self.idle_timeout}s)."
                    )
                    self._kill_server(mname, info)
                    if self.model_name == mname:
                        self.model_name = None
            except Exception:
                pass

    # ──────────────────────────────────────────────────────────────────────────
    # Client factory
    # ──────────────────────────────────────────────────────────────────────────

    def _get_client(self, model_name: Optional[str] = None) -> openai.OpenAI:
        """
        Returns an OpenAI client pointed at the running llama-server for
        *model_name*.  Auto-loads the model if not already running.
        Also refreshes the LRU timestamp so the idle-watchdog doesn't evict it.
        """
        target = model_name or self.model_name
        if not target:
            raise ValueError("No model specified. Call load_model() first.")

        info = self._get_server_info(target)
        if not info:
            if not self.load_model(target):
                raise RuntimeError(f"Could not load model '{target}'.")
            info = self._get_server_info(target)

        # Refresh LRU timestamp
        try:
            self._get_registry_file(target).touch()
        except Exception:
            pass

        if not info:
            raise RuntimeError(f"Model '{target}' failed to start.")
        return openai.OpenAI(base_url=info["url"], api_key="sk-no-key-required")

    def _execute_with_retry(self, func: Callable, *args, **kwargs):
        """
        Retries *func* up to 60 times when the server returns 503 (model still
        loading) or a connection error occurs.
        """
        retries = 60
        for i in range(retries):
            try:
                return func(*args, **kwargs)
            except openai.InternalServerError as e:
                if getattr(e, "status_code", None) == 503:
                    if i % 10 == 0:
                        ASCIIColors.message(
                            f"Server loading (503) – retrying … ({i + 1}/{retries})"
                        )
                    time.sleep(2)
                    continue
                raise
            except openai.BadRequestError as e:
                # 400 = malformed payload (e.g. 'System message cannot contain
                # images.'). Retrying is pointless; log the server's body and
                # re-raise so the caller sees the true cause.
                ASCIIColors.error(f"[llama_cpp_server] Request rejected 400: {e}")
                raise
            except openai.APIConnectionError:
                if i % 10 == 0:
                    ASCIIColors.warning(
                        f"Connection error – retrying … ({i + 1}/{retries})"
                    )
                time.sleep(2)
                continue
        return func(*args, **kwargs)

    # ──────────────────────────────────────────────────────────────────────────
    # Core generation helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _resolve(self, value, default):
        """Returns *value* if not None, else *default*."""
        return value if value is not None else default

    def _build_extra_body(self, **kw) -> dict:
        """Assembles llama.cpp-specific extra_body params."""
        body: Dict[str, Any] = {}
        if kw.get("top_k") is not None:
            body["top_k"] = kw["top_k"]
        if kw.get("repeat_penalty") is not None:
            body["repeat_penalty"] = kw["repeat_penalty"]
        if kw.get("repeat_last_n") is not None:
            body["repeat_last_n"] = kw["repeat_last_n"]
        if kw.get("n_predict") is not None:
            body["n_predict"] = kw["n_predict"]

        # thinking / reasoning flags (supported by modern llama.cpp / openai builds)
        think = kw.get("think")
        reasoning_effort = kw.get("reasoning_effort")

        if (think is False and reasoning_effort is None) or reasoning_effort in ("none", "off", "disabled", "false", "0"):
            body["thinking"] = False
            body.setdefault("chat_template_kwargs", {})["thinking"] = False
        elif think is True or (reasoning_effort is not None and reasoning_effort not in ("none", "off", "disabled", "false", "0")):
            body["thinking"] = True
            body.setdefault("chat_template_kwargs", {})["thinking"] = True
            if reasoning_effort is not None:
                body["reasoning_effort"] = reasoning_effort
        elif think is False:
            body["thinking"] = False
            body.setdefault("chat_template_kwargs", {})["thinking"] = False

        if kw.get("reasoning_summary") is not None:
            body["reasoning_summary"] = kw["reasoning_summary"]
        return body

    def _stream_completion(self, completion, callback: Optional[Callable]) -> str:
        """Drains a streaming completion and feeds chunks to *callback*.

        Guarantees balanced  thinking...</think> delimiters: if the stream ends
        while still in thinking mode (no content chunk followed), the closing
        tag is emitted at end-of-stream so downstream artefact/stream parsers
        never see an unbalanced block.

        Content chunks are ALWAYS accumulated regardless of reasoning state —
        a model that emits reasoning first and content second must still yield
        the content in the returned string.
        """
        full: List[str] = []
        in_thinking = False
        finish_reason: Optional[str] = None

        for chunk in completion:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

            reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            content = getattr(delta, "content", "") or ""

            if reasoning:
                if not in_thinking:
                    in_thinking = True
                    if callback:
                        callback(" thinking\n", MSG_TYPE.MSG_TYPE_CHUNK)
                    full.append(" thinking\n")
                full.append(reasoning)
                if callback:
                    if not callback(reasoning, MSG_TYPE.MSG_TYPE_CHUNK):
                        break

            if content:
                if in_thinking:
                    in_thinking = False
                    if callback:
                        callback("\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
                    full.append("\n</think>\n")
                full.append(content)
                if callback:
                    if not callback(content, MSG_TYPE.MSG_TYPE_CHUNK):
                        break

        # Flush any dangling think block so the accumulated output is balanced.
        if in_thinking:
            if callback:
                callback("\n</think>\n", MSG_TYPE.MSG_TYPE_CHUNK)
            full.append("\n</think>\n")

        result = "".join(full)
        if not result.strip():
            ASCIIColors.warning(
                f"[LlamaCppServerBinding] Streaming produced empty output "
                f"(finish_reason={finish_reason!r}). The model may have hit "
                f"max_tokens, a stop sequence, or returned no tokens."
            )
        return result

    def _stream_raw_completion(self, completion, callback: Optional[Callable]) -> str:
        """Drains a streaming raw (completions) response."""
        full = []
        for chunk in completion:
            content = chunk.choices[0].text or ""
            full.append(content)
            if callback:
                if not callback(content, MSG_TYPE.MSG_TYPE_CHUNK):
                    break
        return "".join(full)

    # ──────────────────────────────────────────────────────────────────────────
    # generate_text  (raw completion endpoint)
    # ──────────────────────────────────────────────────────────────────────────

    def generate_text(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        system_prompt: str = "",
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        repeat_last_n: Optional[int] = None,
        seed: Optional[int] = None,
        n_threads: Optional[int] = None,
        ctx_size: Optional[int] = None,
        streaming_callback: Optional[Callable] = None,
        split: Optional[bool] = False,
        user_keyword: Optional[str] = "!@>user:",
        ai_keyword: Optional[str] = "!@>assistant:",
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generates text via the /v1/completions endpoint.

        When *images* are supplied OR when *system_prompt* is non-empty the call
        is automatically promoted to the /v1/chat/completions endpoint so that
        the richer message format (including vision payloads) is used.
        """
        # Resolve defaults
        n_predict    = self._resolve(n_predict,    self.default_n_predict or 1024)
        temperature  = self._resolve(temperature,  self.default_temperature or 0.7)
        top_k        = self._resolve(top_k,        self.default_top_k or 40)
        top_p        = self._resolve(top_p,        self.default_top_p or 0.9)
        repeat_penalty = self._resolve(repeat_penalty, self.default_repeat_penalty or 1.1)
        repeat_last_n  = self._resolve(repeat_last_n,  self.default_repeat_last_n or 64)
        seed         = self._resolve(seed,         self.default_seed)
        cb           = streaming_callback or self.default_streaming_callback
        do_stream    = self._resolve(stream, True if cb else (self.default_stream or False))

        ASCIIColors.info(
            f"[LlamaCppServerBinding.generate_text] think={think}, reasoning_effort={reasoning_effort}"
        )

        try:
            client = self._get_client()

            # If images or a system_prompt are present, delegate to chat endpoint
            if images or system_prompt:
                messages: List[Dict[str, Any]] = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                user_content: Any
                if images:
                    parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
                    for img in images:
                        encoded = _encode_image(img)
                        if encoded:
                            parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": encoded},
                                }
                            )
                    user_content = parts
                else:
                    user_content = prompt
                messages.append({"role": "user", "content": user_content})
                return self._run_chat_messages(
                    messages,
                    n_predict=n_predict, stream=do_stream, temperature=temperature,
                    top_k=top_k, top_p=top_p, repeat_penalty=repeat_penalty,
                    repeat_last_n=repeat_last_n, seed=seed, cb=cb,
                    think=think, reasoning_effort=reasoning_effort,
                    reasoning_summary=reasoning_summary,
                )

            extra_body = self._build_extra_body(
                top_k=top_k, repeat_penalty=repeat_penalty,
                repeat_last_n=repeat_last_n, n_predict=n_predict,
                think=think, reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
            )
            extra_kw: Dict[str, Any] = {}
            if seed is not None:
                extra_kw["seed"] = seed

            def _do():
                return client.completions.create(
                    model=self.model_name,
                    prompt=prompt,
                    max_tokens=n_predict,
                    temperature=temperature,
                    top_p=top_p,
                    stream=do_stream,
                    extra_body=extra_body,
                    **extra_kw,
                )

            completion = self._execute_with_retry(_do)

            if do_stream:
                return self._stream_raw_completion(completion, cb)

            choice = completion.choices[0]
            text = choice.text
            if not text:
                finish_reason = getattr(choice, "finish_reason", None)
                raise RuntimeError(
                    f"llama-server returned an empty completion "
                    f"(finish_reason={finish_reason!r}, model={self.model_name!r}). "
                    f"Check the server log via get_server_logs()."
                )
            return text
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(
                f"[LlamaCppServerBinding.generate_text] Generation failed: {e}"
            )
            raise


    # ──────────────────────────────────────────────────────────────────────────
    # generate_from_messages  (raw messages list)
    # ──────────────────────────────────────────────────────────────────────────

    def generate_from_messages(
        self,
        messages: List[Dict],
        n_predict: Optional[int] = None,
        stream: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        repeat_last_n: Optional[int] = None,
        seed: Optional[int] = None,
        n_threads: Optional[int] = None,
        ctx_size: Optional[int] = None,
        streaming_callback: Optional[Callable] = None,
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        **kwargs,
    ) -> Union[str, dict]:
        """
        Generates a response directly from an OpenAI-style messages list.
        This is the low-level counterpart to *_chat* for callers that already
        hold a formatted message list.
        """
        n_predict   = self._resolve(n_predict,   self.default_n_predict or 16000)
        temperature = self._resolve(temperature, self.default_temperature or 0.7)
        top_k       = self._resolve(top_k,       self.default_top_k or 40)
        top_p       = self._resolve(top_p,       self.default_top_p or 0.9)
        repeat_penalty = self._resolve(repeat_penalty, self.default_repeat_penalty or 1.1)
        repeat_last_n  = self._resolve(repeat_last_n,  self.default_repeat_last_n or 64)
        seed        = self._resolve(seed, self.default_seed)
        cb          = streaming_callback or self.default_streaming_callback
        do_stream   = self._resolve(stream, True if cb else (self.default_stream or False))

        ASCIIColors.debug(
            f"[LlamaCppServerBinding.generate_from_messages] think={think}, reasoning_effort={reasoning_effort}"
        )

        try:
            return self._run_chat_messages(
                messages,
                n_predict=n_predict, stream=do_stream, temperature=temperature,
                top_k=top_k, top_p=top_p, repeat_penalty=repeat_penalty,
                repeat_last_n=repeat_last_n, seed=seed, cb=cb,
                think=think, reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
            )
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(
                f"[LlamaCppServerBinding.generate_from_messages] Generation failed: {e}"
            )
            raise

    # ──────────────────────────────────────────────────────────────────────────
    # Shared chat-completions inner method
    # ──────────────────────────────────────────────────────────────────────────

    def _run_chat_messages(
        self,
        messages: List[Dict],
        n_predict: int,
        stream: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        repeat_last_n: int,
        seed: Optional[int],
        cb: Optional[Callable],
        think: Optional[bool] = False,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
    ) -> Union[str, dict]:
        """
        Internal helper – all public generation methods funnel through here
        when targeting /v1/chat/completions.
        """
        ASCIIColors.debug(
            f"[LlamaCppServerBinding._run_chat_messages] think={think}, reasoning_effort={reasoning_effort}"
        )

        client = self._get_client()
        alternated_messages = self.clean_and_alternate_messages(messages)
        extra_body = self._build_extra_body(
            top_k=top_k, repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            think=think, reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
        )
        extra_kw: Dict[str, Any] = {}
        if seed is not None:
            extra_kw["seed"] = seed

        def _do():
            return client.chat.completions.create(
                model=self.model_name,
                messages=alternated_messages,
                max_tokens=n_predict,
                temperature=temperature,
                top_p=top_p,
                stream=stream,
                extra_body=extra_body,
                **extra_kw,
            )

        response = self._execute_with_retry(_do)
        if stream:
            return self._stream_completion(response, cb)

        choice = response.choices[0]
        content = choice.message.content
        finish_reason = getattr(choice, "finish_reason", None)

        if not content:
            # Fail-safe: a 0-token answer kills the discussion loop. If the
            # model emitted only reasoning (or nothing), surface the raw
            # reasoning so the turn never dies silently.
            reasoning = getattr(choice.message, "reasoning_content", None) or getattr(
                choice.message, "reasoning", None
            )
            if reasoning:
                ASCIIColors.warning(
                    "[LlamaCppServerBinding] Model returned empty content but non-empty "
                    "reasoning. Surfacing reasoning to avoid a 0-token response."
                )
                return str(reasoning)

            # No content AND no reasoning: this is a genuine silent failure.
            # Raise so the caller (agent loop) can surface it instead of
            # spinning through stall rounds.
            raise RuntimeError(
                f"llama-server returned an empty response "
                f"(finish_reason={finish_reason!r}, model={self.model_name!r}). "
                f"Possible causes: max_tokens too low, stop sequence matched "
                f"immediately, or the model failed to produce tokens. "
                f"Check the server log via get_server_logs()."
            )

        return content

    # ──────────────────────────────────────────────────────────────────────────
    # Tokenize / detokenize / count_tokens
    # ──────────────────────────────────────────────────────────────────────────

    def _server_base_url(self, client: openai.OpenAI) -> str:
        """Returns the raw base URL string, stripping any '/v1' suffix."""
        url = str(client.base_url).rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url

    def tokenize(self, text: str) -> list:
        """
        Tokenises *text* via the llama-server's /tokenize endpoint.
        Falls back to character-level split on failure.
        """
        try:
            client = self._get_client()
            base = self._server_base_url(client)

            def _do():
                r = requests.post(
                    f"{base}/tokenize", json={"content": text}, timeout=30
                )
                if r.status_code == 503:
                    raise openai.InternalServerError(
                        "Model loading", response=r, body=None
                    )
                r.raise_for_status()
                return r

            r = self._execute_with_retry(_do)
            return r.json().get("tokens", [])
        except Exception as e:
            ASCIIColors.warning(f"tokenize() fell back to char-split: {e}")
            return list(text)

    def detokenize(self, tokens: list) -> str:
        """
        Detokenises *tokens* via /detokenize.
        Falls back to str-join on failure.
        """
        try:
            client = self._get_client()
            base = self._server_base_url(client)

            def _do():
                r = requests.post(
                    f"{base}/detokenize", json={"tokens": tokens}, timeout=30
                )
                if r.status_code == 503:
                    raise openai.InternalServerError(
                        "Model loading", response=r, body=None
                    )
                r.raise_for_status()
                return r

            r = self._execute_with_retry(_do)
            return r.json().get("content", "")
        except Exception as e:
            ASCIIColors.warning(f"detokenize() fell back to str-join: {e}")
            return "".join(map(str, tokens))

    def count_tokens(self, text: str) -> int:
        """Returns the number of tokens in *text* (via tokenize endpoint)."""
        toks = self.tokenize(text)
        return len(toks)

    # ──────────────────────────────────────────────────────────────────────────
    # Embeddings
    # ──────────────────────────────────────────────────────────────────────────

    def embed(self, text: str, **kwargs) -> List[float]:
        """
        Returns the embedding vector for *text* via /v1/embeddings.
        The server must have been started with --embedding (which we always do).
        """
        client = self._get_client()

        def _do():
            return client.embeddings.create(input=text, model=self.model_name)

        result = self._execute_with_retry(_do)
        return result.data[0].embedding

    # ──────────────────────────────────────────────────────────────────────────
    # Context size
    # ──────────────────────────────────────────────────────────────────────────

    def _get_ctx_size(self, model_name: Optional[str] = None) -> Optional[int]:
        """
        Returns the context size for *model_name* (defaults to current model).
        Query order:
          1. Live server /props endpoint (exact for the running instance).
          2. Hardcoded lookup table in the base class.
          3. Constructor default.
        """
        target = model_name or self.model_name
        if not target:
            return self.default_ctx_size or self.n_ctx

        info = self._get_server_info(target)
        if info:
            try:
                base = info["url"].rstrip("/")
                if base.endswith("/v1"):
                    base = base[:-3]
                r = requests.get(f"{base}/props", timeout=5)
                if r.status_code == 200:
                    props = r.json()
                    # Check default_generation_settings first (modern llama-server)
                    gen_settings = props.get("default_generation_settings", {})
                    if "n_ctx" in gen_settings and int(gen_settings["n_ctx"]) > 1:
                        return int(gen_settings["n_ctx"])

                    # Check top-level context keys (never use total_slots which is slot concurrency)
                    for key in ("n_ctx", "ctx_size", "context_size"):
                        if key in props and int(props[key]) > 1:
                            return int(props[key])
            except Exception as e:
                ASCIIColors.warning(f"Could not query /props for ctx size: {e}")

        # Fall back to the base-class hardcoded lookup WITHOUT re-entering the
        # _get_ctx_size hook (calling super().get_ctx_size() here recurses
        # infinitely: get_ctx_size -> _get_ctx_size -> super().get_ctx_size).
        return self._resolve_known_ctx_size(target)

    # ──────────────────────────────────────────────────────────────────────────
    # Model info / listing
    # ──────────────────────────────────────────────────────────────────────────

    def get_model_info(self) -> dict:
        """Returns metadata about the current binding and active model."""
        info: Dict[str, Any] = {
            "binding_name": BindingName,
            "version": "enhanced",
            "active_model": self.model_name,
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "n_parallel": self.n_parallel,
        }
        reg = self._get_server_info(self.model_name) if self.model_name else None
        if reg:
            info["server_url"] = reg["url"]
            info["server_pid"] = reg["pid"]
            info["server_port"] = reg["port"]
        return info

    def get_server_logs(self) -> str:
        """
        Returns the last N lines of the server log, where N is defined by server_log_depth.
        """
        if not self.model_name:
            return "No model currently loaded."

        safe_name = "".join(c for c in self.model_name if c.isalnum() or c in ("-", "_", "."))
        log_file_path = self.servers_dir / f"{safe_name}_error.log"

        if not log_file_path.exists():
            return f"Log file for model '{self.model_name}' does not exist."

        try:
            with open(log_file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                depth = getattr(self, "server_log_depth", 500)
                tail_lines = lines[-depth:] if len(lines) > depth else lines
                return "\n".join(line.rstrip() for line in tail_lines)
        except Exception as e:
            return f"Failed to read server logs: {e}"

    def list_mmproj_models(self) -> List[Dict[str, Any]]:
        """
        Lists all multimodal vision projector files (.mmproj, mmproj-*.gguf) found in models_dir.
        """
        projectors = []
        if not self.models_dir.exists():
            return projectors

        candidates = set()
        for f in self.models_dir.rglob("*"):
            if not f.is_file():
                continue
            name_lower = f.name.lower()
            if "mmproj" in name_lower and (name_lower.endswith(".gguf") or name_lower.endswith(".mmproj") or name_lower.endswith(".bin")):
                candidates.add(f)

        for f in sorted(candidates, key=lambda p: p.name.lower()):
            projectors.append({
                "model_name": f.name,
                "name": f.name,
                "size": f.stat().st_size,
                "created": time.ctime(f.stat().st_ctime),
            })
        return projectors

    def list_models(self) -> List[Dict[str, Any]]:
        """
        Lists all GGUF model files found in *models_dir*, enriched with
        running-status information from the live registry.
        """
        models = []
        if not self.models_dir.exists():
            return models

        # Build a quick lookup of running models
        running: Dict[str, Dict] = {}
        for rf in self.servers_dir.glob("*.json"):
            try:
                with open(rf, "r") as f:
                    data = json.load(f)
                if psutil.pid_exists(data["pid"]):
                    running[data["model_name"]] = data
            except Exception:
                pass

        # Recurse into subfolders: many HF GGUF repos publish each quantisation
        # in its own subfolder (e.g. ``UD-Q8_K_XL/model-00001-of-00002.gguf``).
        for f in sorted(self.models_dir.rglob("*.gguf")):
            if "mmproj" in f.name.lower():
                continue
            # Split-GGUF parts are keyed by their relative path so shards living
            # in different folders stay distinct; skip non-first shards.
            rel_name = f.relative_to(self.models_dir).as_posix()
            if re.search(r"-\d{5}-of-\d{5}\.gguf$", f.name):
                if "00001-of-" not in f.name:
                    continue

            entry: Dict[str, Any] = {
                "model_name": rel_name,
                "owned_by": "local",
                "created": time.ctime(f.stat().st_ctime),
                "size": f.stat().st_size,
                "running": rel_name in running or f.name in running,
            }
            running_key = rel_name if rel_name in running else (f.name if f.name in running else None)
            if running_key is not None:
                entry["server_port"] = running[running_key].get("port")
                entry["server_pid"] = running[running_key].get("pid")

            # Multimodal?
            mm_reg = self._load_mm_registry()
            if rel_name in mm_reg:
                entry["mmproj"] = mm_reg[rel_name]
            elif f.name in mm_reg:
                entry["mmproj"] = mm_reg[f.name]
            elif self._find_mmproj(f) is not None:
                entry["mmproj"] = self._find_mmproj(f).name  # type: ignore

            models.append(entry)
        return models

    def ps(self) -> List[Dict[str, Any]]:
        """
        Returns a list of *currently running* model servers enriched with
        process-level resource stats (CPU, memory).
        """
        result = []
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                with open(rf, "r") as f:
                    data = json.load(f)
                pid = data.get("pid")
                if not psutil.pid_exists(pid):
                    rf.unlink(missing_ok=True)
                    continue
                proc = psutil.Process(pid)
                mem = proc.memory_info()
                cpu = proc.cpu_percent(interval=0.1)
                result.append(
                    {
                        "model_name": data.get("model_name"),
                        "pid": pid,
                        "port": data.get("port"),
                        "url": data.get("url"),
                        "started_at": data.get("started_at"),
                        "cpu_percent": cpu,
                        "rss_mb": round(mem.rss / 1024 / 1024, 1),
                        "vms_mb": round(mem.vms / 1024 / 1024, 1),
                        "context_size": self.n_ctx,
                    }
                )
            except Exception as e:
                ASCIIColors.warning(f"ps() skipped entry {rf.name}: {e}")
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Model zoo
    # ──────────────────────────────────────────────────────────────────────────

    def _load_zoo_from_description(self) -> List[Dict[str, Any]]:
        """Builds the zoo list from description.yaml's ``pull_model`` templates.

        Single source of truth: adding or removing a ``templates:`` entry in
        ``description.yaml`` automatically updates ``get_zoo()`` — no hardcoded
        list lives here anymore.

        Mapping from template → zoo entry:
          template.name                        → entry["name"]
          template.description                 → entry["description"]
          template.size (optional)             → entry["size"]
          template.parameters.repo_id          → entry["link"]
          template.parameters.filename         → entry["filename"]
          template.parameters.mmproj_repo_id   → entry["mmproj_repo_id"] (if set)
          template.parameters.mmproj_filename  → entry["mmproj_filename"] (if set)

        Returns ``[]`` when description.yaml is missing/malformed, or when the
        binding does not declare a ``pull_model`` command with templates.
        """
        desc_path = Path(__file__).parent / "description.yaml"
        if not desc_path.is_file():
            ASCIIColors.warning(
                f"description.yaml not found at {desc_path}; zoo is empty."
            )
            return []
        try:
            with open(desc_path, "r", encoding="utf-8") as f:
                desc = yaml.safe_load(f) or {}
        except Exception as e:
            ASCIIColors.warning(f"Failed to read description.yaml for zoo: {e}")
            return []

        for cmd in desc.get("commands") or []:
            if not isinstance(cmd, dict):
                continue
            if str(cmd.get("name", "")).lower() != "pull_model":
                continue
            entries: List[Dict[str, Any]] = []
            for t in cmd.get("templates") or []:
                if not isinstance(t, dict):
                    continue
                params = t.get("parameters") or {}
                if not isinstance(params, dict):
                    continue
                link = params.get("repo_id")
                filename = params.get("filename")
                if not link or not filename:
                    continue
                entry: Dict[str, Any] = {
                    "name": str(t.get("name") or filename),
                    "description": str(t.get("description") or ""),
                    "size": str(t.get("size") or ""),
                    "type": "gguf",
                    "link": str(link),
                    "filename": str(filename),
                }
                if params.get("mmproj_repo_id"):
                    entry["mmproj_repo_id"] = str(params["mmproj_repo_id"])
                if params.get("mmproj_filename"):
                    entry["mmproj_filename"] = str(params["mmproj_filename"])
                entries.append(entry)
            return entries
        return []

    def get_zoo(self, force_reload: bool = False) -> Dict[str, Any]:
        """Instance-level accessor delegating to the module-level :func:`get_zoo`."""
        return get_zoo(force_reload=force_reload)

    def list_zoo_families(self) -> List[Dict[str, Any]]:
        """Trusted GGUF provider families scouted by :meth:`refresh_zoo`.

        Each entry carries ``key``, ``label``, ``orgs``, ``repo_patterns`` and a
        short ``description``. These are the maintainers the live refresh path
        knows how to query on Hugging Face.
        """
        return _get_zoo_hub().list_trusted_families()

    def get_zoo_tree(self) -> Dict[str, Any]:
        """Structured ``maintainer → family → model → quants`` view of the zoo.

        Built from the current catalogue (:func:`get_zoo`), so it reflects both
        curated entries and anything discovered by :meth:`refresh_zoo`.
        """
        return _get_zoo_hub().build_zoo_tree(self.get_zoo())

    def refresh_zoo(
        self,
        families: Optional[Union[List[str], str]] = None,
        write: bool = True,
        token: Optional[str] = None,
        max_repos: int = 60,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """Refresh the zoo from Hugging Face by scouting trusted families.

        Scans the licensed provider families (unsloth, bartowski, mistralai,
        ggml-org …) for repositories that ship llama.cpp-compatible GGUF
        quantizations, merges the discovered quants into the current catalogue
        (curated entries and their notes are preserved) and — when ``write`` is
        true — persists the result back to ``zoo.yaml``.

        Args:
            families: Family keys to scout (None → every trusted family).
            write: Persist the merged catalogue to ``zoo.yaml``.
            token: Optional Hugging Face token (for gated/private repos).
            max_repos: Upper bound of repositories scanned per organisation.
            progress_callback: Optional progress sink.

        Returns:
            ``{"status": bool, "message": str, "stats": {...}}``.
        """
        hub = _get_zoo_hub()
        if isinstance(families, str):
            families = [f.strip() for f in families.split(",") if f.strip()] or None
        try:
            merged, stats = hub.refresh_zoo(
                self.get_zoo(),
                family_keys=families,
                token=token,
                max_repos=max_repos,
                progress=progress_callback,
            )
            if write:
                hub.write_zoo_yaml(Path(__file__).with_name("zoo.yaml"), merged)

            global _ZOO_CACHE
            with _ZOO_LOCK:
                _ZOO_CACHE = merged

            message = (
                f"Zoo refreshed from {len(stats.get('families') or [])} family(ies): "
                f"{stats.get('added', 0)} added, {stats.get('updated', 0)} updated."
            )
            if progress_callback:
                progress_callback({"status": "success", "message": message})
            return {"status": True, "message": message, "stats": stats}
        except Exception as exc:  # pragma: no cover - network / env dependent
            trace_exception(exc)
            if progress_callback:
                progress_callback({"status": "error", "message": str(exc)})
            return {"status": False, "message": str(exc), "stats": {}}

    def _build_flat_zoo_catalog(self) -> List[Dict[str, Any]]:
        """Flatten ``zoo.yaml`` into a deterministic list of installable rows.

        The raw catalog groups variants under each model (``{"models": {...}}``)
        which the admin API cannot serve directly (it returns a list, and each
        row must be individually installable). This produces one row per
        (model, variant) pair. Rows are ordered by the model's insertion order
        then by variant order, so the integer ``index`` assigned here addresses
        the same entry in :meth:`download_from_zoo` every time.
        """
        catalog = self.get_zoo()
        models = catalog.get("models", {}) if isinstance(catalog, dict) else {}
        if not isinstance(models, dict):
            return []

        hardware = detect_system_capability()
        rows: List[Dict[str, Any]] = []
        flat_index = 0
        for model_id, entry in models.items():
            if not isinstance(entry, dict):
                continue
            repo = entry.get("repo") or model_id
            mmproj_files = entry.get("mmproj_files") or []
            mmproj_names: List[str] = []
            if isinstance(mmproj_files, list):
                for mp in mmproj_files:
                    if isinstance(mp, dict) and mp.get("file"):
                        mmproj_names.append(str(mp["file"]))
            variants = entry.get("variants") or []
            if not isinstance(variants, list):
                variants = []
            recommended_config = entry.get("recommended_config")
            params_b = entry.get("params_b")
            active_params_b = entry.get("active_params_b")
            entry_min_vram = entry.get("min_vram_gb")
            has_mmproj = bool(mmproj_names)
            for variant in variants:
                if not isinstance(variant, dict):
                    continue
                resolved = adapt_config_to_hardware(
                    recommended_config,
                    hardware=hardware,
                    size_gb=variant.get("size_gb"),
                    has_mmproj=has_mmproj,
                )
                rows.append(
                    {
                        "index": flat_index,
                        "model_id": model_id,
                        "name": variant.get("file") or entry.get("name") or model_id,
                        "model_name": entry.get("name") or model_id,
                        "repo": repo,
                        "maintainer": entry.get("maintainer"),
                        "family": entry.get("family"),
                        "filename": variant.get("file"),
                        "quant": variant.get("quant"),
                        "size_gb": variant.get("size_gb"),
                        "notes": variant.get("notes"),
                        "description": entry.get("description"),
                        "context_size": entry.get("context_size"),
                        "tags": entry.get("tags") or [],
                        "mmproj_files": mmproj_names,
                        "has_mmproj": has_mmproj,
                        "params_b": params_b,
                        "active_params_b": active_params_b,
                        "min_vram_gb": entry_min_vram,
                        "recommended_config": recommended_config,
                        "resolved_config": resolved,
                        "fits": resolved.get("fits", False),
                    }
                )
                flat_index += 1
        return rows

    def list_models_zoo(self) -> List[Dict[str, Any]]:
        """Public, list-shaped zoo catalogue consumed by the admin UI.

        Returns one entry per downloadable variant with a stable ``index`` so
        the management front-end can render a flat table and install any row by
        index (see :meth:`download_from_zoo`). Each row already carries a
        hardware-adapted ``resolved_config`` and a ``fits`` flag (computed in
        :meth:`_build_flat_zoo_catalog`), so this method is a thin alias.
        """
        return self._build_flat_zoo_catalog()

    def get_system_capability(self) -> Dict[str, Any]:
        """Detected host capability (VRAM/RAM tier) used to size model configs."""
        return detect_system_capability()

    def resolve_zoo_config(
        self,
        index: int,
        model_id: Optional[str] = None,
        hardware: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return a launch-config dict for a zoo entry adapted to this system.

        Mirrors :meth:`download_from_zoo`'s two addressing modes (global flat
        ``index`` or ``model_id`` + per-model ``index``). The returned dict
        merges the zoo's ``recommended_config`` with VRAM-aware adaptations
        (context window, KV-cache precision, layer offload) so a caller can
        drop it straight into a model profile / binding kwargs.

        Returns ``{}`` when the entry cannot be resolved.
        """
        flat_rows = self._build_flat_zoo_catalog()
        if not flat_rows:
            return {}
        row: Optional[Dict[str, Any]] = None
        if model_id is not None:
            model_rows = [r for r in flat_rows if r["model_id"] == model_id]
            if not model_rows or not (0 <= index < len(model_rows)):
                return {}
            row = model_rows[index]
        else:
            if not (0 <= index < len(flat_rows)):
                return {}
            row = flat_rows[index]
        return adapt_config_to_hardware(
            row.get("recommended_config"),
            hardware=hardware,
            size_gb=row.get("size_gb"),
            has_mmproj=bool(row.get("has_mmproj")),
        )

    def download_from_zoo(
        self,
        index: int,
        progress_callback: Optional[Callable[[dict], None]] = None,
        model_id: Optional[str] = None,
    ) -> dict:
        """Download the ``index``-th variant from the model zoo catalog.

        The catalog is the dict returned by :func:`get_zoo` shaped as
        ``{"models": {model_id: {"repo": ..., "variants": [...], ...}}}``.
        Entries are flattened deterministically (stable model_id ordering then
        variant order) so ``index`` addresses the same variant every call.

        Args:
            index: Zero-based position in the flattened variant list.
            progress_callback: Optional progress sink forwarded to pull_model.
            model_id: Optional explicit model id; when omitted the first model
                in the catalog is used.

        Returns:
            The dict returned by :meth:`pull_model` on success, or an error dict.
        """
        flat_rows = self._build_flat_zoo_catalog()
        if not flat_rows:
            return {"status": False, "message": "Model zoo is empty or unavailable."}

        # Resolve the target row. Two addressing modes share one catalogue so the
        # admin UI (flat index) and programmatic callers (model_id + local index)
        # always pick the same artifact:
        #   * ``model_id`` given -> ``index`` is the variant position THAT model.
        #   * ``model_id`` omitted -> ``index`` is the global flat position.
        if model_id is not None:
            model_rows = [r for r in flat_rows if r["model_id"] == model_id]
            if not model_rows:
                return {"status": False, "message": f"Unknown model id '{model_id}'."}
            if not (0 <= index < len(model_rows)):
                return {"status": False, "message": "Index out of bounds."}
            row = model_rows[index]
        else:
            if not (0 <= index < len(flat_rows)):
                return {"status": False, "message": "Index out of bounds."}
            row = flat_rows[index]

        repo = row.get("repo")
        filename = row.get("filename")
        if not repo or not filename:
            return {"status": False, "message": "Zoo entry missing repo or filename."}

        mmproj_names = row.get("mmproj_files") or []
        mmproj_filename = mmproj_names[0] if mmproj_names else None

        return self.pull_model(
            repo,
            filename,
            mmproj_repo_id=repo if mmproj_filename else None,
            mmproj_filename=mmproj_filename,
            progress_callback=progress_callback,
        )

    def install_model(self, index: int, callback: Optional[Callable[[dict], None]] = None, model_id: Optional[str] = None) -> dict:
        """Admin-UI install entry point (alias of :meth:`download_from_zoo`).

        The management backend calls ``install_model(index=...)`` for any zoo
        binding; this bridge lets llama.cpp zoo rows install through the same
        pipeline. ``callback`` is the progress sink the backend injects.
        """
        return self.download_from_zoo(index=index, progress_callback=callback, model_id=model_id)

    def _flatten_into_models_dir(self, downloaded: Path) -> Path:
        """Move a downloaded file to ``models_dir`` root and return its new path.

        Hugging Face ``hf_hub_download`` mirrors the repo's folder layout, so a
        file requested as ``sub/dir/model.gguf`` lands under
        ``models_dir/sub/dir/model.gguf``. llama.cpp servers, the mm-proj
        registry and ``list_models`` all key on the BASENAME, so we flatten
        downloads to a single, predictable location. If the file is already at
        the root (or the move is impossible) the original path is returned.
        """
        src = Path(downloaded)
        if not src.exists():
            return src
        if src.parent == self.models_dir:
            return src
        dest = self.models_dir / src.name
        try:
            if dest.exists():
                # Already flattened by a previous run (resume) — reuse it.
                try:
                    src.unlink()
                except Exception:
                    pass
                return dest
            import shutil
            shutil.move(str(src), str(dest))
            # Best-effort cleanup of now-empty intermediate directories.
            parent = src.parent
            while parent != self.models_dir and parent.is_dir():
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
            return dest
        except Exception as e:
            ASCIIColors.warning(f"Could not flatten '{src}' to models root: {e}")
            return src

    def pull_model(
        self,
        repo_id: str,
        filename: str,
        mmproj_repo_id: Optional[str] = None,
        mmproj_filename: Optional[str] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """
        Downloads a GGUF model (and optional mmproj) from Hugging Face.
        Handles split-GGUF archives transparently.
        """
        try:
            match = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", filename)
            files: List[str] = []
            if match:
                base, total = match.group(1), int(match.group(3))
                ASCIIColors.info(f"Split GGUF detected – {total} parts.")
                for i in range(1, total + 1):
                    files.append(f"{base}-{i:05d}-of-{total:05d}.gguf")
            else:
                files.append(filename)

            downloaded_paths: List[Path] = []
            for part in files:
                ASCIIColors.info(f"Downloading '{part}' from '{repo_id}' …")
                if progress_callback:
                    progress_callback(
                        {"status": "downloading", "message": f"Downloading {part}", "completed": 0, "total": 100}
                    )
                p = hf_hub_download(
                    repo_id=repo_id,
                    filename=part,
                    local_dir=self.models_dir,
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                downloaded_paths.append(self._flatten_into_models_dir(Path(p)))
                ASCIIColors.success(f"Downloaded '{part}'.")

            if mmproj_filename:
                proj_repo = mmproj_repo_id or repo_id
                ASCIIColors.info(f"Downloading mmproj '{mmproj_filename}' …")
                proj_path = hf_hub_download(
                    repo_id=proj_repo,
                    filename=mmproj_filename,
                    local_dir=self.models_dir,
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                proj_path = self._flatten_into_models_dir(Path(proj_path))
                ASCIIColors.success(f"Downloaded mmproj '{mmproj_filename}'.")
                # Bind by BASENAME: servers and the mm-registry are keyed by the
                # flattened filename, not the repo-relative subfolder path.
                self.bind_multimodal_model(Path(filename).name, proj_path.name)

            msg = f"Successfully downloaded '{filename}'"
            if mmproj_filename:
                msg += f" and bound with projector '{mmproj_filename}'"
            if progress_callback:
                progress_callback({"status": "success", "message": msg, "completed": 100, "total": 100})

            return {"status": True, "message": msg, "path": str(downloaded_paths[0])}
        except Exception as e:
            trace_exception(e)
            err = str(e)
            if progress_callback:
                progress_callback({"status": "error", "message": err})
            return {"status": False, "error": err}

    # ──────────────────────────────────────────────────────────────────────────
    # Binary diagnostics & source build fallback
    # ──────────────────────────────────────────────────────────────────────────

    def binary_info(self) -> dict:
        """Diagnose the installed ``llama-server`` binary and host runtime.

        Returns whether the binary exists and actually runs, the host glibc
        version (Linux), and the loader error verbatim when it cannot start.
        This lets users understand *why* a prebuilt update fails (e.g. the
        modern builds require GLIBC >= 2.38) without reading server logs.
        """
        exe = self._get_server_executable()
        info: Dict[str, Any] = {
            "path": str(exe),
            "exists": exe.exists(),
            "host_glibc": self._get_host_glibc_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "runs": False,
            "loader_error": None,
        }
        if exe.exists():
            ok, detail = self._validate_binary_runs(exe)
            info["runs"] = ok
            if not ok:
                info["loader_error"] = detail
                glibc = info["host_glibc"]
                if glibc and glibc < (2, 38):
                    info["hint"] = (
                        f"Host glibc {glibc[0]}.{glibc[1]} is too old for the "
                        f"prebuilt binaries (need GLIBC >= 2.38). Run "
                        f"'build_from_source' to compile llama.cpp locally, or "
                        f"use the official Docker image / upgrade the OS."
                    )
        else:
            info["hint"] = "No binary installed. Run the 'update' or 'install_sdcpp' command."
        return info

    def build_from_source(
        self,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Build ``llama-server`` from source (fallback for old-glibc hosts).

        Clones llama.cpp, configures with CMake (using the detected backend),
        and installs the resulting ``llama-server`` into ``bin_dir``. This is
        the reliable remediation when prebuilt Linux binaries require a newer
        glibc than the host provides.

        Requires a C++ toolchain and CMake ≥ 3.14 (git optional — a source
        tarball is used as fallback). Returns ``{"status", "message"}``.
        """
        import tempfile

        if self._locate_server_binary(self.bin_dir) is not None:
            ok, _ = self._validate_binary_runs(self._get_server_executable())
            if ok:
                return {"status": True, "message": "A working binary is already installed."}

        # Toolchain check.
        cmake = shutil.which("cmake")
        if not cmake:
            return {
                "status": False,
                "message": (
                    "CMake not found. Install build tools (cmake + a C++ compiler), "
                    "or use the official llama.cpp Docker image on this host."
                ),
            }

        source_dir: Optional[Path] = None
        build_root = Path(tempfile.mkdtemp(prefix="llamacpp_src_"))
        try:
            # Obtain sources: prefer git clone, fall back to release tarball.
            git = shutil.which("git")
            cloned = False
            if git:
                try:
                    ASCIIColors.info("Cloning llama.cpp (shallow) …")
                    subprocess.run(
                        [git, "clone", "--depth", "1",
                         "https://github.com/ggml-org/llama.cpp.git", str(build_root / "src")],
                        check=True, capture_output=True, text=True, timeout=600,
                    )
                    source_dir = build_root / "src"
                    cloned = True
                except Exception as exc:
                    ASCIIColors.warning(f"git clone failed ({exc}); trying tarball …")
            if not cloned:
                ASCIIColors.info("Downloading llama.cpp source tarball …")
                tarball = build_root / "src.tar.gz"
                self._download_to(
                    "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz",
                    tarball,
                    progress_callback=progress_callback,
                    stage_label="llama.cpp source tarball",
                )
                extract_dir = build_root / "extract"
                extract_dir.mkdir(parents=True, exist_ok=True)
                self._extract_archive(tarball, extract_dir)
                tops = [p for p in extract_dir.iterdir() if p.is_dir()]
                if not tops:
                    return {"status": False, "message": "Source tarball was empty."}
                source_dir = tops[0]

            build_dir = source_dir / "build"
            build_dir.mkdir(parents=True, exist_ok=True)

            # Choose the backend. CUDA also requires the *toolkit* (``nvcc``),
            # not just the driver, otherwise CMake's enable_language(CUDA)
            # aborts with CMAKE_CUDA_COMPILER-NOTFOUND.
            want_cuda = (
                self.detect_hardware() == "cuda"
                and self._cuda_toolkit_available()
            )
            if self.detect_hardware() == "cuda" and not want_cuda:
                ASCIIColors.warning(
                    "NVIDIA GPU detected but the CUDA toolkit (nvcc) is not installed; "
                    "building a CPU-only llama-server. Install the CUDA toolkit and "
                    "rebuild to enable GPU acceleration."
                )

            def _configure_and_build(use_cuda: bool):
                # Always start from a clean build dir so a failed CUDA configure
                # does not poison the CPU retry.
                if build_dir.exists():
                    shutil.rmtree(build_dir, ignore_errors=True)
                build_dir.mkdir(parents=True, exist_ok=True)
                cfg_args = [cmake, "-B", str(build_dir), "-S", str(source_dir),
                            "-DLLAMA_BUILD_SERVER=ON", "-DCMAKE_BUILD_TYPE=Release"]
                if use_cuda:
                    cfg_args.append("-DGGML_CUDA=ON")
                ASCIIColors.info(
                    f"Configuring llama.cpp build ({'CUDA' if use_cuda else 'CPU'}) 🏗️"
                )
                subprocess.run(cfg_args, check=True, capture_output=True, text=True, timeout=1200)
                ASCIIColors.info("Building llama-server (this can take a while) ⏳")
                subprocess.run(
                    [cmake, "--build", str(build_dir), "--config", "Release",
                     "--target", "llama-server", "-j"],
                    check=True, capture_output=True, text=True, timeout=3600,
                )

            try:
                _configure_and_build(want_cuda)
            except subprocess.CalledProcessError as e:
                if not want_cuda:
                    detail = (e.stderr or e.stdout or str(e))[-1500:]
                    return {"status": False, "message": f"Build failed: {detail}"}
                # CUDA attempt failed at configure/build — retry CPU-only so the
                # user still gets a working (if slower) server.
                ASCIIColors.warning(
                    "CUDA build failed; retrying as a CPU-only build. "
                    f"CUDA error: {(e.stderr or e.stdout or str(e))[-400:]}"
                )
                try:
                    _configure_and_build(False)
                except subprocess.CalledProcessError as e2:
                    detail = (e2.stderr or e2.stdout or str(e2))[-1500:]
                    return {"status": False, "message": f"Build failed (CPU fallback): {detail}"}

            built = self._locate_server_binary(build_dir)
            if built is None:
                return {"status": False, "message": "Build finished but no llama-server artifact was found."}

            # Validate the freshly-built binary before promoting.
            ok, detail = self._validate_binary_runs(built)
            if not ok:
                return {"status": False, "message": f"Built binary failed to run: {detail}"}

            # Promote into bin_dir (co-locating runtime libs).
            destination = self._get_server_executable()
            shutil.copy2(built, destination)
            for sibling in built.parent.iterdir():
                if sibling.is_file() and sibling.name != built.name and (
                    sibling.suffix in (".so", ".dll", ".dylib")
                    or ".so." in sibling.name
                ):
                    shutil.copy2(sibling, self.bin_dir / sibling.name)
            if platform.system() != "Windows":
                os.chmod(destination, 0o755)

            ASCIIColors.success("llama.cpp built and installed from source.")
            return {"status": True, "message": "llama.cpp built from source and installed successfully."}
        except subprocess.CalledProcessError as exc:
            tail = (exc.stderr or exc.stdout or "")[-2000:]
            return {"status": False, "message": f"Build failed: {tail}"}
        except Exception as exc:
            return {"status": False, "message": f"Build failed: {exc}"}
        finally:
            shutil.rmtree(build_root, ignore_errors=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Cleanup
    # ──────────────────────────────────────────────────────────────────────────

    def cleanup_orphans_if_needed(self):
        """
        Called at interpreter exit.  Performs a lightweight registry scan and
        removes stale entries left by crashed processes.
        """
        for rf in list(self.servers_dir.glob("*.json")):
            try:
                with open(rf, "r") as f:
                    data = json.load(f)
                if not psutil.pid_exists(data.get("pid", -1)):
                    rf.unlink(missing_ok=True)
            except Exception:
                rf.unlink(missing_ok=True)

    def __del__(self):
        if hasattr(self, "_watchdog_stop"):
            self._watchdog_stop.set()
