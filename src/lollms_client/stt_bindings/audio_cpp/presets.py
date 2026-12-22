
"""audio.cpp ASR (speech-to-text) families, hardware tiers and model catalogue.

Pure logic, no heavy imports. Reuses the backend normalisation from the audio.cpp
TTS package so there is a single source of truth for backend names/aliases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from lollms_client.tts_bindings.audio_cpp.presets import (  # noqa: F401
    BACKENDS,
    DEFAULT_BACKEND,
    detect_backend,
    normalize_backend,
)

DEFAULT_TASK = "asr"


@dataclass(frozen=True)
class AsrModelEntry:
    """An ASR-capable package hosted in ``audio-cpp/audio.cpp-gguf``."""

    id: str
    name: str
    family: str
    repo: str
    file: str
    size_mb: int
    description: str
    languages: tuple = ("en",)
    streaming: bool = False
    diarization: bool = False
    timestamps: bool = False
    license: str = "unknown"
    tags: tuple = ()
    quant: str = "Q8_0"


# Curated ASR families from the audio-cpp/audio.cpp-gguf matrix.
CATALOG: List[AsrModelEntry] = [
    AsrModelEntry(
        id="qwen3_asr",
        name="Qwen3-ASR 0.6B",
        family="qwen3_asr",
        repo="audio-cpp/audio.cpp-gguf",
        file="Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf",
        size_mb=640,
        description="Default offline multilingual transcriber (0.6B, Q8_0). Great accuracy/size balance.",
        languages=("en", "zh", "fr", "de", "es", "ja", "ko"),
        timestamps=True,
        license="Apache-2.0",
        tags=("multilingual", "default", "offline"),
    ),
    AsrModelEntry(
        id="qwen3_asr_1_7b",
        name="Qwen3-ASR 1.7B",
        family="qwen3_asr",
        repo="audio-cpp/audio.cpp-gguf",
        file="Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf",
        size_mb=1800,
        description="Larger Qwen3-ASR 1.7B build for the highest multilingual accuracy.",
        languages=("en", "zh", "fr", "de", "es", "ja", "ko"),
        timestamps=True,
        license="Apache-2.0",
        tags=("multilingual", "quality", "large"),
    ),
    AsrModelEntry(
        id="parakeet_tdt",
        name="Parakeet-TDT 0.6B v3",
        family="parakeet_tdt",
        repo="audio-cpp/audio.cpp-gguf",
        file="Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf",
        size_mb=620,
        description="Fast English ASR with word-level timestamps (NVIDIA Parakeet-TDT).",
        languages=("en",),
        timestamps=True,
        license="CC-BY-4.0",
        tags=("fast", "english", "timestamps"),
    ),
    AsrModelEntry(
        id="nemotron_asr",
        name="Nemotron-3.5-ASR 0.6B",
        family="nemotron_asr",
        repo="audio-cpp/audio.cpp-gguf",
        file="Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf",
        size_mb=640,
        description="Streaming 0.6B checkpoint optimised for low-latency live recognition.",
        languages=("en",),
        streaming=True,
        license="Apache-2.0",
        tags=("streaming", "low-latency", "english"),
    ),
    AsrModelEntry(
        id="voxtral_realtime",
        name="Voxtral-Mini-4B-Realtime",
        family="voxtral_realtime",
        repo="audio-cpp/audio.cpp-gguf",
        file="Voxtral-Mini-4B-Realtime-2602-GGUF/voxtral-mini-4b-realtime-2602-bf16.gguf",
        size_mb=2400,
        description="Real-time multilingual streaming ASR (Voxtral Mini 4B).",
        languages=("en", "fr", "de", "es", "it", "pt"),
        streaming=True,
        license="Apache-2.0",
        tags=("streaming", "multilingual", "large"),
    ),
    AsrModelEntry(
        id="vibevoice_asr",
        name="VibeVoice-ASR",
        family="vibevoice_asr",
        repo="audio-cpp/audio.cpp-gguf",
        file="VibeVoice-ASR-GGUF/vibevoice-asr-q8_0.gguf",
        size_mb=1500,
        description="ASR with built-in speaker diarization (speaker turns).",
        languages=("en", "zh"),
        diarization=True,
        timestamps=True,
        license="MIT",
        tags=("diarization", "multilingual"),
    ),
]

CATALOG_BY_ID: Dict[str, AsrModelEntry] = {e.id: e for e in CATALOG}


def get_entry(model_id: Optional[str]) -> Optional[AsrModelEntry]:
    """Case-insensitive lookup of an ASR catalogue entry by id, name or family."""
    if not model_id:
        return None
    key = model_id.strip().lower()
    if key in CATALOG_BY_ID:
        return CATALOG_BY_ID[key]
    for entry in CATALOG:
        if entry.name.lower() == key or entry.family.lower() == key:
            return entry
    return None


def default_model_id() -> str:
    return CATALOG[0].id


# ── Hardware tiers ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AsrTier:
    name: str
    min_ram_gb: float
    preferred_ids: tuple
    max_model_gb: float
    backend: str = "cpu"


TIERS: List[AsrTier] = [
    AsrTier("low", 0.0, ("parakeet_tdt", "qwen3_asr"), 0.9, "cpu"),
    AsrTier("mid", 4.0, ("qwen3_asr", "parakeet_tdt"), 1.0, "cpu"),
    AsrTier("high", 8.0, ("qwen3_asr", "vibevoice_asr", "qwen3_asr_1_7b"), 2.0, "cuda"),
    AsrTier("ultra", 16.0, ("vibevoice_asr", "voxtral_realtime", "qwen3_asr_1_7b"), 3.0, "cuda"),
]
TIERS_BY_NAME: Dict[str, AsrTier] = {t.name: t for t in TIERS}


def select_tier(ram_gb: Optional[float] = None, override: Optional[str] = None) -> AsrTier:
    """Picks the richest hardware tier affordable, or the named ``override``."""
    if override and override in TIERS_BY_NAME:
        return TIERS_BY_NAME[override]
    if override and override != "auto":
        return TIERS_BY_NAME["low"]
    if ram_gb is None:
        try:
            from lollms_client.tts_bindings.audio_cpp.presets import detect_ram_gb
            ram_gb = detect_ram_gb()
        except Exception:
            ram_gb = 0.0
    chosen = TIERS[0]
    for tier in TIERS:
        if float(ram_gb) >= tier.min_ram_gb:
            chosen = tier
    return chosen


def default_model_for(tier: Optional[AsrTier]) -> Optional[AsrModelEntry]:
    """Picks the first catalogue entry that fits ``tier``."""
    if tier is None:
        return CATALOG[0]
    for mid in tier.preferred_ids:
        entry = CATALOG_BY_ID.get(mid)
        if entry and entry.size_mb <= tier.max_model_gb * 1024:
            return entry
    return CATALOG[0]


def entry_to_zoo_dict(entry: AsrModelEntry) -> Dict[str, str]:
    """Renders a catalogue entry in the ``{name, description, size, type, link}``
    shape required by :meth:`LollmsSTTBinding.get_zoo`."""
    size = f"~{entry.size_mb} MB" if entry.size_mb < 1024 else f"~{entry.size_mb / 1024:.1f} GB"
    return {
        "name": entry.name,
        "description": entry.description,
        "size": size,
        "type": "gguf",
        "link": entry.id,
    }
