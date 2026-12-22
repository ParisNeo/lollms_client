
"""Hugging Face download + user profile persistence for the STT binding.

The download machinery is shared with the audio.cpp TTS package (one code path
for ``huggingface_hub`` / ``requests`` fallback). Profiles are stored per
modality so STT and TTS model registries stay independent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from lollms_client.tts_bindings.audio_cpp.hub import (  # noqa: F401
    download_file,
    find_exact,
    list_repo_files,
    match_pattern,
)

ZOO_FILE = Path(__file__).with_name("zoo.yaml")


def load_zoo_file() -> List[Dict[str, Any]]:
    """Loads the curated ASR ``zoo.yaml`` shipped next to the binding."""
    import yaml

    try:
        data = yaml.safe_load(ZOO_FILE.read_text(encoding="utf-8")) or {}
    except Exception:
        return []

    models = data.get("models") or {}
    out: List[Dict[str, Any]] = []
    iterable = models.items() if isinstance(models, dict) else enumerate(models)
    for key, entry in iterable:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("id") or key).strip()
        out.append(_normalize_entry(mid, entry))
    return out


def _normalize_entry(model_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    size = entry.get("size") or entry.get("size_mb")
    if isinstance(size, (int, float)) and size < 4096:
        size_label = f"~{int(size)} MB"
    elif isinstance(size, str) and size:
        size_label = size
    else:
        size_label = "unknown"
    return {
        "id": model_id,
        "name": entry.get("name") or model_id,
        "family": entry.get("family") or "",
        "task": entry.get("task") or "asr",
        "repo": entry.get("repo") or "",
        "file": entry.get("file") or "",
        "quant": entry.get("quant") or "",
        "size": size_label,
        "type": entry.get("type") or "gguf",
        "description": entry.get("description") or "",
        "languages": entry.get("languages") or [],
        "streaming": bool(entry.get("streaming", False)),
        "diarization": bool(entry.get("diarization", False)),
        "timestamps": bool(entry.get("timestamps", False)),
        "license": entry.get("license") or "",
        "tags": entry.get("tags") or [],
        "link": entry.get("link") or model_id,
    }


class Profiles:
    """User-registered audio.cpp ASR models (``<models_path>/profiles.json``)."""

    def __init__(self, models_path: Path):
        self.path = models_path / "profiles.json"

    def load(self) -> Dict[str, Dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def register(
        self,
        name: str,
        model_path: str,
        family: str,
        language: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model file not found: {model_path}")
        if not family:
            raise ValueError("'family' is required (e.g. 'qwen3_asr', 'parakeet_tdt')")
        data = self.load()
        data[name] = {
            "family": family,
            "path": str(Path(model_path).resolve()),
            "task": "asr",
            "language": language,
            "extra_args": list(extra_args or []),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data[name]

    def remove(self, name: str) -> bool:
        data = self.load()
        if name in data:
            data.pop(name)
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return True
        return False
