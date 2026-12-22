
"""Hugging Face download helpers, zoo loading and user profile persistence.

``huggingface_hub`` is used when available (resumable, cached downloads); a
plain ``requests`` streaming fallback keeps the binding usable in a minimal
install. Nothing here imports a heavy ML stack.
"""

from __future__ import annotations

import fnmatch
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

Progress = Callable[[dict], None]
ZOO_FILE = Path(__file__).with_name("zoo.yaml")


# ── Zoo ──────────────────────────────────────────────────────────────────────

def load_zoo_file() -> List[Dict[str, Any]]:
    """Loads the curated ``zoo.yaml`` catalogue shipped next to the binding.

    Returns a flat list of model dicts, each guaranteed to carry at least
    ``id``, ``name``, ``family``, ``repo``, ``file``, ``size`` and ``type``.
    """
    try:
        data = yaml.safe_load(ZOO_FILE.read_text(encoding="utf-8")) or {}
    except Exception:
        return []

    models = data.get("models") or {}
    out: List[Dict[str, Any]] = []
    if isinstance(models, dict):
        for fallback_id, entry in models.items():
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or fallback_id).strip()
            out.append(_normalize_zoo_entry(mid, entry))
    elif isinstance(models, list):
        for idx, entry in enumerate(models):
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or entry.get("name") or f"model_{idx}").strip()
            out.append(_normalize_zoo_entry(mid, entry))
    return out


def _normalize_zoo_entry(model_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    variants = entry.get("variants") or []
    first_file = entry.get("file") or ""
    quant = entry.get("quant") or ""
    if not first_file and isinstance(variants, list) and variants:
        v0 = variants[0] if isinstance(variants[0], dict) else {}
        first_file = v0.get("file", "")
        quant = quant or v0.get("quant", "")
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
        "task": entry.get("task") or "tts",
        "repo": entry.get("repo") or "",
        "file": first_file,
        "variant": quant,
        "variants": variants if isinstance(variants, list) else [],
        "size": size_label,
        "type": entry.get("type") or "gguf",
        "description": entry.get("description") or "",
        "voices": entry.get("voices") or [],
        "languages": entry.get("languages") or [],
        "license": entry.get("license") or "",
        "tags": entry.get("tags") or [],
        "cloning": bool(entry.get("cloning", False)),
        "link": entry.get("link") or model_id,
    }


# ── Repository listing / download ────────────────────────────────────────────

def list_repo_files(repo_id: str, token: Optional[str] = None, revision: Optional[str] = None) -> List[str]:
    from huggingface_hub import list_repo_files as _list
    return _list(repo_id, token=token or None, revision=revision)


def find_exact(files: List[str], name: str) -> Optional[str]:
    return next((f for f in files if f == name or Path(f).name == name), None)


def match_pattern(files: List[str], pattern: str) -> List[str]:
    return [f for f in files if fnmatch.fnmatch(f, pattern) or fnmatch.fnmatch(Path(f).name, pattern)]


def download_file(
    repo_id: str,
    filename: str,
    dest: Path,
    token: Optional[str] = None,
    revision: Optional[str] = None,
    progress: Optional[Callable[..., None]] = None,
) -> Path:
    """Downloads one repository file to ``dest/<basename>`` (idempotent)."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / Path(filename).name
    if target.exists():
        return target

    def _emit(msg: str):
        if progress:
            try:
                progress(msg)
            except TypeError:
                progress({"status": "downloading", "message": msg})

    _emit(f"downloading {repo_id}/{filename}")
    try:
        from huggingface_hub import hf_hub_download

        got = hf_hub_download(
            repo_id,
            filename,
            token=token or None,
            revision=revision,
            local_dir=str(dest / ".dl"),
        )
        shutil.move(got, target)
        shutil.rmtree(dest / ".dl", ignore_errors=True)
        return target
    except ImportError:
        pass

    import requests

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "lollms_client-audio_cpp"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, stream=True, timeout=120, headers=headers) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with open(target, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                if progress and total:
                    try:
                        progress({"status": "downloading", "message": filename, "completed": done, "total": total})
                    except TypeError:
                        pass
    return target


# ── User profiles ────────────────────────────────────────────────────────────

class Profiles:
    """User-registered audio.cpp models.

    Stored in ``<models_path>/profiles.json`` as ``{name: {family, path, task,
    voice, language, instruct, extra_args}}`` so a downloaded GGUF can be
    referenced by a short alias afterwards.
    """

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
        task: str = "tts",
        voice: Optional[str] = None,
        language: Optional[str] = None,
        instruct: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model file not found: {model_path}")
        if not family:
            raise ValueError("'family' is required (e.g. 'kokoro_tts', 'supertonic')")
        data = self.load()
        data[name] = {
            "family": family,
            "path": str(Path(model_path).resolve()),
            "task": task or "tts",
            "voice": voice,
            "language": language,
            "instruct": instruct,
            "extra_args": list(extra_args or []),
            "reference_audio": reference_audio,
            "reference_text": reference_text,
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
