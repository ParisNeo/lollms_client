
"""audio.cpp model families, quantisation ladder and hardware-aware presets.

Pure logic, no heavy imports. Mirrors the ``audio-cpp/audio.cpp-gguf`` Hugging
Face repository layout: every model package lives in its own folder and ships
one or more ``.gguf`` files that embed their ``audiocpp.model_spec.*`` metadata,
so a single ``--model <file>`` is enough for ``audiocpp_cli`` to run.

The catalogue below is used by :mod:`hub` to resolve a *model id* (e.g.
``kokoro_82m``) to a concrete repo + filename, and by the binding to pick a
sane default per detected device (``cpu`` / ``cuda`` / ``vulkan`` / ``metal``).
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

# ── Backends ─────────────────────────────────────────────────────────────────

# audio.cpp backends (from `audiocpp_cli --help`): cpu, cuda, hip (rocm alias),
# vulkan, metal, webgpu, sycl, best. NPUs surface through sycl/webgpu or an
# explicit backend implementation, so common vendor names are aliased below.
BACKENDS = ("cpu", "cuda", "hip", "rocm", "vulkan", "metal", "webgpu", "sycl", "best")
DEFAULT_BACKEND = "cpu"

# Friendly aliases -> canonical audio.cpp backend name.
_BACKEND_ALIASES = {
    "auto": None,          # resolved by detect_backend()
    "gpu": "best",
    "nvidia": "cuda",
    "cu": "cuda",
    "amd": "hip",
    "rocm": "hip",
    "hip": "hip",
    "vk": "vulkan",
    "apple": "metal",
    "mps": "metal",
    "npu": "sycl",         # Intel/other NPUs typically go through SYCL
    "intel": "sycl",
    "directml": "webgpu",
    "dml": "webgpu",
}


def normalize_backend(value: Optional[str]) -> str:
    """Coerces a user/caller backend string to a supported audio.cpp backend."""
    v = (value or "").strip().lower()
    if not v or v == "auto":
        return detect_backend()
    if v in _BACKEND_ALIASES:
        mapped = _BACKEND_ALIASES[v]
        return mapped if mapped else detect_backend()
    if v.startswith("cpu"):
        return "cpu"
    return v if v in BACKENDS else DEFAULT_BACKEND


def detect_backend() -> str:
    """Best-effort hardware probe. Never raises, never invokes a model."""
    if sys.platform == "darwin":
        return "metal"
    if shutil.which("nvidia-smi"):
        return "cuda"
    # audio.cpp ships a portable Vulkan build for Windows/Linux that works on
    # AMD, Intel and NVIDIA alike; otherwise fall back to plain CPU.
    if os.environ.get("AUDIOCPP_PREFER_VULKAN", "1") != "0" and sys.platform in ("win32", "linux"):
        return "vulkan"
    return "cpu"


# ── Hardware tiers ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HardwareTier:
    """Coarse description of the host used to choose a fitting model."""

    name: str
    min_ram_gb: float
    preferred_families: tuple  # ordered model ids
    max_model_gb: float
    backend: str = "cpu"


# Ordered from smallest to largest; ``select_tier`` picks the richest tier the
# host can afford. Values are deliberately conservative so low-end machines can
# run a model instead of swapping.
TIERS: List[HardwareTier] = [
    HardwareTier(
        "low",
        min_ram_gb=0.0,
        preferred_families=("pocket_tts_small", "pocket_tts", "piper_tts"),
        max_model_gb=0.3,
        backend="cpu",
    ),
    HardwareTier(
        "mid",
        min_ram_gb=4.0,
        preferred_families=("kokoro_82m", "pocket_tts", "supertonic_3"),
        max_model_gb=0.6,
        backend="cpu",
    ),
    HardwareTier(
        "high",
        min_ram_gb=8.0,
        preferred_families=("kokoro_82m", "supertonic_3", "qwen3_tts_base"),
        max_model_gb=3.5,
        backend="cuda",
    ),
    HardwareTier(
        "ultra",
        min_ram_gb=16.0,
        preferred_families=("qwen3_tts_voicedesign", "qwen3_tts_base", "stable_audio_small"),
        max_model_gb=4.0,
        backend="cuda",
    ),
]
TIERS_BY_NAME: Dict[str, HardwareTier] = {t.name: t for t in TIERS}


def detect_ram_gb() -> float:
    """Returns total system RAM in GiB, or 0.0 when it cannot be probed."""
    try:  # POSIX
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
    except Exception:
        pass
    try:  # Windows
        import ctypes

        class _MEMSTATUS(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMSTATUS()
        stat.dwLength = ctypes.sizeof(_MEMSTATUS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def select_tier(ram_gb: Optional[float] = None, override: Optional[str] = None) -> HardwareTier:
    """Picks the richest hardware tier affordable, or the named ``override``."""
    if override and override in TIERS_BY_NAME:
        return TIERS_BY_NAME[override]
    if override and override != "auto":
        return TIERS_BY_NAME["low"]
    ram = detect_ram_gb() if ram_gb is None else float(ram_gb)
    chosen = TIERS[0]
    for tier in TIERS:
        if ram >= tier.min_ram_gb:
            chosen = tier
    return chosen


# ── Model catalogue ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelEntry:
    """A TTS-capable package hosted in ``audio-cpp/audio.cpp-gguf``."""

    id: str
    name: str
    family: str
    task: str
    repo: str
    file: str
    size_mb: int
    description: str
    voices: tuple = ()
    languages: tuple = ("en",)
    license: str = "unknown"
    tags: tuple = ()
    quant: str = "Q8_0"


# Sizes are the documented on-disk figures (see audio.cpp README / model cards).
# Only models known to be TTS (or TTS-compatible) are listed here — the zoo is
# dedicated to speech synthesis.
CATALOG: List[ModelEntry] = [
    ModelEntry(
        id="kokoro_82m",
        name="Kokoro 82M",
        family="kokoro_tts",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf",
        size_mb=190,
        description="Fast, natural-sounding 82M TTS with built-in voice presets. Great CPU starting point.",
        voices=("af_heart", "af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"),
        languages=("en-us", "en-gb"),
        license="Apache-2.0",
        tags=("small", "fast", "cpu", "english"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="pocket_tts",
        name="PocketTTS (English)",
        family="pocket_tts",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf",
        size_mb=128,
        description="Ultra-lightweight Kyutai PocketTTS; ideal for low-hardware hosts and fast previews.",
        voices=(),
        languages=("en",),
        license="CC-BY-4.0",
        tags=("small", "fast", "cpu", "low-hardware"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="pocket_tts_fr",
        name="PocketTTS (French)",
        family="pocket_tts",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf",
        size_mb=128,
        description="French PocketTTS package (CC-BY-4.0). Q8_0 may show slight drift; BF16 is cleaner.",
        voices=(),
        languages=("fr",),
        license="CC-BY-4.0",
        tags=("small", "french", "low-hardware"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="pocket_tts_small",
        name="PocketTTS Small (18M)",
        family="pocket_tts_small",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="PocketTTS-Small-GGUF/pocket-tts-small-18m-f32.gguf",
        size_mb=75,
        description="Ultra-tiny 18M parameter PocketTTS variant (F32). Smallest possible TTS footprint.",
        voices=(),
        languages=("en",),
        license="CC-BY-4.0",
        tags=("tiny", "cpu", "low-hardware"),
        quant="F32",
    ),
    ModelEntry(
        id="supertonic_3",
        name="Supertonic 3",
        family="supertonic",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="Supertonic-3-GGUF/supertonic-3-f16.gguf",
        size_mb=256,
        description="Fast multilingual TTS. Use F16 or orig — Q8 is unsupported for this family.",
        voices=("M1", "M2", "F1", "F2"),
        languages=("en", "fr", "de", "es", "it", "pt"),
        license="BigScience OpenRAIL-M",
        tags=("multilingual", "fast"),
        quant="F16",
    ),
    ModelEntry(
        id="piper_tts",
        name="Piper TTS",
        family="piper_tts",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="Piper-TTS-GGUF/piper-tts-orig.gguf",
        size_mb=63,
        description="Classic ultra-lightweight VITS-based local TTS (MIT).",
        voices=(),
        languages=("en", "fr", "de"),
        license="MIT",
        tags=("tiny", "cpu", "low-hardware"),
        quant="orig",
    ),
    ModelEntry(
        id="qwen3_tts_base",
        name="Qwen3-TTS 1.7B Base",
        family="qwen3_tts",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="Qwen3-TTS-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf",
        size_mb=2765,
        description="High-quality Qwen3-TTS with zero-shot voice cloning from a reference WAV.",
        voices=(),
        languages=("en", "zh", "fr", "de", "es", "ja"),
        license="Apache-2.0",
        tags=("quality", "cloning", "large"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="qwen3_tts_voicedesign",
        name="Qwen3-TTS 1.7B VoiceDesign",
        family="qwen3_tts",
        task="vdes",
        repo="audio-cpp/audio.cpp-gguf",
        file="Qwen3-TTS-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
        size_mb=2888,
        description="Generates new voices from a natural-language description (--instruct).",
        voices=(),
        languages=("en", "zh", "fr", "de"),
        license="Apache-2.0",
        tags=("quality", "voice-design", "large"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="moss_tts_nano",
        name="MOSS-TTS Nano 100M",
        family="moss_tts_nano",
        task="tts",
        repo="audio-cpp/audio.cpp-gguf",
        file="MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf",
        size_mb=120,
        description="Compact 100M TTS model (Apache-2.0).",
        voices=(),
        languages=("en", "zh"),
        license="Apache-2.0",
        tags=("small", "fast"),
        quant="Q8_0",
    ),
    ModelEntry(
        id="chatterbox",
        name="Chatterbox (voice cloning)",
        family="chatterbox",
        task="clon",
        repo="audio-cpp/audio.cpp-gguf",
        file="Chatterbox-GGUF/chatterbox-q8_0.gguf",
        size_mb=1500,
        description="MIT-licensed English voice-cloning model (F16 and Q8_0 builds available).",
        voices=(),
        languages=("en",),
        license="MIT",
        tags=("cloning", "english"),
        quant="Q8_0",
    ),
]

CATALOG_BY_ID: Dict[str, ModelEntry] = {e.id: e for e in CATALOG}


def get_entry(model_id: str) -> Optional[ModelEntry]:
    """Case-insensitive lookup of a catalogue entry by id or name."""
    if not model_id:
        return None
    key = model_id.strip().lower()
    if key in CATALOG_BY_ID:
        return CATALOG_BY_ID[key]
    for entry in CATALOG:
        if entry.name.lower() == key or entry.family.lower() == key:
            return entry
    return None


def default_model_for(tier: Optional[HardwareTier]) -> Optional[ModelEntry]:
    """Picks the first catalogue entry that fits ``tier``."""
    if tier is None:
        return CATALOG[0]
    for mid in tier.preferred_families:
        entry = CATALOG_BY_ID.get(mid)
        if entry and entry.size_mb <= tier.max_model_gb * 1024:
            return entry
    return CATALOG[0]


def entry_to_zoo_dict(entry: ModelEntry) -> Dict[str, str]:
    """Renders a catalogue entry in the ``{name, description, size, type, link}``
    shape required by :meth:`LollmsTTSBinding.get_zoo`."""
    size = f"~{entry.size_mb} MB" if entry.size_mb < 1024 else f"~{entry.size_mb / 1024:.1f} GB"
    return {
        "name": entry.name,
        "description": entry.description,
        "size": size,
        "type": "gguf",
        "link": entry.id,
    }
