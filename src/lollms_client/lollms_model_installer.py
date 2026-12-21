
"""Modality-agnostic local model installation service.

This module is the single entry point for *installing local models from the
bundled zoom catalogues* across every local binding (LLM, TTI, TTS, STT, TTV,
TTM). Instead of each app/entry-point (CLI wizard, lollms_code GUI, REST/admin
UI, embedding hosts) re-implementing "list → pick → download → bind projector →
register profile", everything funnels through :class:`LocalModelInstaller`.

Design goals
------------
* **One catalogue.** Each local binding ships a ``zoo.yaml`` next to its module.
  :data:`ZOO_REGISTRY` maps a modality to the binding(s) that own a local zoo
  and a reader that normalises the binding's raw zoo data into a
  :class:`ModelEntry`. The installer enumerates them, so every front-end sees
  the *same* list.
* **Hardware-aware.** Entries carry ``min_vram_gb`` and a ``recommended_config``;
  the installer adapts both to the host's detected capability
  (:class:`lollms_client.lollms_config_simple.HardwareProfile`) and marks each
  entry ``fits``.
* **Uniform install.** :meth:`LocalModelInstaller.install` yields a stream of
  progress events covering runtime provisioning, weight download, projector
  binding and two-tier profile registration — so a caller needs exactly one
  loop and no llama.cpp-specific knowledge (``-ngl``, ``--ctk``, ``mmproj`` …).
* **Backward compatible.** Bindings keep their existing ``get_zoo`` /
  ``download_from_zoo`` / ``install_model`` methods; the installer sits on top
  and only requires each binding to expose ``_raw_zoo()`` (or a ``zoo.yaml``).

The installer is intentionally import-light (stdlib + PyYAML) so it can be used
from the config wizard even before any binding runtime is installed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import yaml

# Local: these are pure helpers with no heavy side-effects.
from lollms_client.lollms_config_simple import (
    HardwareProfile,
    detect_hardware,
)

# ---------------------------------------------------------------------------
# Binding → zoo registry
# ---------------------------------------------------------------------------
#: Maps a binding directory (relative to ``llm_bindings`` / ``tti_bindings`` /
#: ``tts_bindings`` / ``ttv_bindings`` / ``stt_bindings``) to its modality and
#: the runtime it needs. The zoo file is always ``<binding_dir>/zoo.yaml``.
#:
#: Every entry is ``binding_name -> (modality, runtime_id)``.
_ZOO_BINDINGS: Dict[str, Tuple[str, Optional[str]]] = {
    "llama_cpp_server": ("llm", "llama_cpp"),
    "sdcpp": ("tti", "sd_cpp"),
}

_MODALITY_DIRS = {
    "llm": "llm_bindings",
    "tti": "tti_bindings",
    "tts": "tts_bindings",
    "ttv": "ttv_bindings",
    "stt": "stt_bindings",
    "ttm": "ttm_bindings",
}

_QUANT_RE = re.compile(r"\b(UD-)?(IQ\d+[A-Za-z0-9_]*|Q\d+_[A-Za-z0-9]+|Q\d+K?_[A-Za-z0-9]+|F16|Q8_0)\b", re.I)
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:GB|GiB)", re.I)


def _pkg_root() -> Path:
    return Path(__file__).parent


def _parse_size_gb(value: Any) -> Optional[float]:
    """Best-effort parse of a size hint into a float number of GB."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = _SIZE_RE.search(str(value))
    if m:
        return float(m.group(1))
    # bare number string
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _infer_quant(filename: str) -> Optional[str]:
    m = _QUANT_RE.search(filename or "")
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Normalised catalogue types
# ---------------------------------------------------------------------------
@dataclass
class Artifact:
    """A single downloadable file (weights shard, projector, …)."""

    repo: str
    filename: str
    subfolder: str = ""
    size_gb: Optional[float] = None
    kind: str = "weights"  # "weights" | "projector"

    @property
    def display(self) -> str:
        return f"{self.repo}/{self.filename}"


@dataclass
class ModelEntry:
    """A normalised, front-end-agnostic model catalogue entry."""

    id: str
    modality: str
    binding: str
    family: str
    title: str
    description: str = ""
    size_gb: Optional[float] = None
    min_vram_gb: Optional[float] = None
    context_size: Optional[int] = None
    params_b: Optional[float] = None
    active_params_b: Optional[float] = None
    capabilities: List[str] = field(default_factory=list)
    artifacts: List[Artifact] = field(default_factory=list)
    projectors: List[Artifact] = field(default_factory=list)
    recommended_config: Dict[str, Any] = field(default_factory=dict)
    runtime: Optional[str] = None
    # Filled by the installer at list-time (hardware-aware)
    fits: Optional[bool] = None
    resolved_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "modality": self.modality,
            "binding": self.binding,
            "family": self.family,
            "title": self.title,
            "description": self.description,
            "size_gb": self.size_gb,
            "min_vram_gb": self.min_vram_gb,
            "context_size": self.context_size,
            "params_b": self.params_b,
            "active_params_b": self.active_params_b,
            "capabilities": list(self.capabilities),
            "artifacts": [
                {"repo": a.repo, "filename": a.filename, "subfolder": a.subfolder,
                 "size_gb": a.size_gb, "kind": a.kind}
                for a in self.artifacts
            ],
            "projectors": [
                {"repo": a.repo, "filename": a.filename, "subfolder": a.subfolder,
                 "size_gb": a.size_gb, "kind": a.kind}
                for a in self.projectors
            ],
            "recommended_config": dict(self.recommended_config),
            "runtime": self.runtime,
            "fits": self.fits,
            "resolved_config": dict(self.resolved_config),
        }


# ---------------------------------------------------------------------------
# Per-binding zoo readers
# ---------------------------------------------------------------------------
def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _entries_from_llama_zoo(binding: str) -> List[ModelEntry]:
    """Normalise llama_cpp_server's dict-shaped ``zoo.yaml``."""
    zoo = _read_yaml(_pkg_root() / "llm_bindings" / binding / "zoo.yaml")
    models = zoo.get("models", {}) if isinstance(zoo, dict) else {}
    if not isinstance(models, dict):
        return []
    out: List[ModelEntry] = []
    for model_id, entry in models.items():
        if not isinstance(entry, dict):
            continue
        repo = entry.get("repo") or model_id
        name = entry.get("name") or model_id
        projectors: List[Artifact] = []
        for mp in entry.get("mmproj_files") or []:
            if isinstance(mp, dict) and mp.get("file"):
                projectors.append(
                    Artifact(repo=repo, filename=str(mp["file"]),
                             size_gb=_parse_size_gb(mp.get("size_gb")),
                             kind="projector")
                )
        caps: List[str] = []
        tagset = {str(t).lower() for t in (entry.get("tags") or [])}
        if projectors or "vision" in tagset or "multimodal" in tagset:
            caps.append("vision")
        if "moe" in tagset or entry.get("active_params_b"):
            caps.append("moe")
        for t in ("reasoning", "coding", "tools"):
            if t in tagset:
                caps.append(t)
        variants = entry.get("variants") or []
        for v in variants:
            if not isinstance(v, dict) or not v.get("file"):
                continue
            filename = str(v["file"])
            out.append(
                ModelEntry(
                    id=f"{binding}:{repo}/{filename}",
                    modality="llm",
                    binding=binding,
                    family=name,
                    title=f"{name} ({v.get('quant') or _infer_quant(filename) or 'quant'})",
                    description=str(entry.get("description") or ""),
                    size_gb=_parse_size_gb(v.get("size_gb")),
                    min_vram_gb=_parse_size_gb(entry.get("min_vram_gb")),
                    context_size=entry.get("context_size"),
                    params_b=entry.get("params_b"),
                    active_params_b=entry.get("active_params_b"),
                    capabilities=caps,
                    artifacts=[Artifact(repo=repo, filename=filename,
                                        size_gb=_parse_size_gb(v.get("size_gb")))],
                    projectors=list(projectors),
                    recommended_config=dict(entry.get("recommended_config") or {}),
                    runtime="llama_cpp",
                )
            )
    return out


def _entries_from_list_zoo(binding: str, modality: str, runtime: Optional[str]) -> List[ModelEntry]:
    """Normalise a list-shaped ``zoo.yaml`` (sdcpp, tts, …)."""
    zoo = _read_yaml(_pkg_root() / _MODALITY_DIRS[modality] / binding / "zoo.yaml")
    models = zoo.get("models", []) if isinstance(zoo, dict) else []
    if not isinstance(models, list):
        return []
    out: List[ModelEntry] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        repo = item.get("repo") or item.get("repo_id")
        filename = item.get("file") or item.get("filename")
        if not repo or not filename:
            continue
        name = str(item.get("name") or filename)
        size_gb = _parse_size_gb(item.get("size_gb") or item.get("size"))
        out.append(
            ModelEntry(
                id=f"{binding}:{repo}/{filename}",
                modality=modality,
                binding=binding,
                family=str(item.get("family") or name),
                title=name,
                description=str(item.get("description") or ""),
                size_gb=size_gb,
                min_vram_gb=_parse_size_gb(item.get("min_vram_gb")),
                context_size=item.get("context_size"),
                params_b=item.get("params_b"),
                capabilities=list(item.get("capabilities") or []),
                artifacts=[Artifact(repo=str(repo), filename=str(filename), size_gb=size_gb)],
                projectors=[],
                recommended_config=dict(item.get("recommended_config") or {}),
                runtime=runtime,
            )
        )
    return out


def read_binding_zoo(binding: str) -> List[ModelEntry]:
    """Read and normalise the zoo for *binding* (from :data:`_ZOO_BINDINGS`)."""
    spec = _ZOO_BINDINGS.get(binding)
    if not spec:
        return []
    modality, runtime = spec
    zoo_path = _pkg_root() / _MODALITY_DIRS[modality] / binding / "zoo.yaml"
    if not zoo_path.is_file():
        return []
    if modality == "llm":
        return _entries_from_llama_zoo(binding)
    return _entries_from_list_zoo(binding, modality, runtime)


# ---------------------------------------------------------------------------
# ZooCapableMixin — shared zoo contract for bindings
# ---------------------------------------------------------------------------
class ZooCapableMixin:
    """Mixin giving a binding a *normalised* zoo API on top of ``zoo.yaml``.

    A binding declares its zoo by pointing ``zoo_binding_name`` at its own
    directory (default: derived from the module name). It only has to provide
    its models directory (``models_path`` / ``models_dir``) and an optional
    ``pull_model``; the mixin supplies:

    * ``get_zoo_entries() -> list[ModelEntry]`` (normalised)
    * ``list_models_zoo() -> list[dict]`` (installer-compatible dicts)
    * ``install_model(entry_or_id_or_index, **kw) -> dict`` (uniform identity)
    * ``download_from_zoo(index, progress_callback) -> dict`` (legacy shim)

    Bindings that already implement ``get_zoo`` keep working; the mixin's
    methods are *additive* and fall back to the binding's own ``pull_model``.
    """

    #: Overridden by subclasses to name the binding directory (e.g. "llama_cpp_server").
    zoo_binding_name: Optional[str] = None

    def _resolve_zoo_binding_name(self) -> str:
        if self.zoo_binding_name:
            return self.zoo_binding_name
        mod = getattr(self.__class__, "__module__", "")
        return mod.split(".")[-1] if mod else ""

    def _resolve_models_dir(self) -> Path:
        for attr in ("models_dir", "models_path"):
            val = getattr(self, attr, None)
            if val:
                return Path(val)
        return Path.home() / "data" / "models"

    def get_zoo_entries(self) -> List["ModelEntry"]:
        """The binding's catalog, normalised (hardware fit is filled by the installer)."""
        return read_binding_zoo(self._resolve_zoo_binding_name())

    def list_models_zoo(self) -> List[Dict[str, Any]]:
        """Installer-compatible dict view of the binding zoo."""
        return [e.to_dict() for e in self.get_zoo_entries()]

    def _download_artifact(
        self,
        artifact: "Artifact",
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Download a single artifact through the binding's ``pull_model`` if present."""
        pull = getattr(self, "pull_model", None)
        if callable(pull):
            try:
                return pull(artifact.repo, artifact.filename, progress_callback=progress_callback)
            except TypeError:
                return pull(artifact.repo, artifact.filename)
        # Default: direct hf_hub_download into the models dir.
        try:
            from huggingface_hub import hf_hub_download
        except Exception as e:  # pragma: no cover - env dependent
            return {"status": False, "message": f"huggingface_hub unavailable: {e}"}
        dest = self._resolve_models_dir()
        dest.mkdir(parents=True, exist_ok=True)
        try:
            path = hf_hub_download(
                repo_id=artifact.repo,
                filename=artifact.filename,
                local_dir=str(dest),
            )
            return {"status": True, "path": str(path),
                    "message": f"Downloaded '{artifact.filename}'."}
        except Exception as e:
            return {"status": False, "message": str(e)}

    def install_model(self, entry_or_id: Any, **kwargs) -> dict:
        """Install a model by :class:`ModelEntry`, id, filename, or flat index.

        Keeps the cross-binding ``install_model`` contract but normalises the
        identity so callers can "install model X" by name, by id, or by index.
        """
        entries = self.get_zoo_entries()
        entry: Optional[ModelEntry] = None
        if isinstance(entry_or_id, ModelEntry):
            entry = entry_or_id
        elif isinstance(entry_or_id, int):
            if 0 <= entry_or_id < len(entries):
                entry = entries[entry_or_id]
        else:
            key = str(entry_or_id or "").strip()
            for e in entries:
                if e.id == key or e.title == key or e.family == key:
                    entry = e
                    break
            if entry is None:
                # match by filename basename
                for e in entries:
                    for a in e.artifacts:
                        if Path(a.filename).name == Path(key).name:
                            entry = e
                            break
                    if entry:
                        break
        if entry is None:
            return {"status": False, "message": f"Model '{entry_or_id}' not found in zoo."}
        cb = kwargs.get("progress_callback")
        results = []
        for art in entry.artifacts:
            results.append(self._download_artifact(art, progress_callback=cb))
        if any(not r.get("status") for r in results):
            return {"status": False, "message": "One or more artifacts failed to download.",
                    "results": results}
        return {"status": True, "message": f"Installed '{entry.title}'.", "results": results}

    def download_from_zoo(self, index: int, progress_callback: Optional[Callable[[dict], None]] = None) -> dict:
        """Legacy index-based shim — delegates to :meth:`install_model`."""
        return self.install_model(index, progress_callback=progress_callback)


# ---------------------------------------------------------------------------
# The installer
# ---------------------------------------------------------------------------
@dataclass
class InstallPlan:
    """Progressive-disclosure summary of what :meth:`LocalModelInstaller.install` does."""

    entry: ModelEntry
    steps: List[Tuple[str, bool]]
    total_gb: float
    min_vram_gb: Optional[float]
    fits: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry": self.entry.to_dict(),
            "steps": [{"label": s, "required": req} for s, req in self.steps],
            "total_gb": self.total_gb,
            "min_vram_gb": self.min_vram_gb,
            "fits": self.fits,
            "warnings": list(self.warnings),
        }


class LocalModelInstaller:
    """Single entry point to list, plan and install local zoo models.

    Example
    -------
    >>> inst = LocalModelInstaller()
    >>> inst.list(modality="llm", only_fitting=True)[0].title
    >>> entry = inst.recommend(modality="llm")
    >>> for event in inst.install(entry):
    ...     print(event["stage"], event["percent"], event["message"])
    """

    def __init__(self, hardware: Optional[HardwareProfile] = None) -> None:
        self._hardware: Optional[HardwareProfile] = hardware

    # -- hardware ---------------------------------------------------------
    @property
    def hardware(self) -> HardwareProfile:
        if self._hardware is None:
            self._hardware = detect_hardware()
        return self._hardware

    def _adapt(self, entry: ModelEntry) -> None:
        """Fill ``fits`` + ``resolved_config`` for *entry* from hardware."""
        hw = self.hardware
        budget = hw.effective_gpu_budget_gb
        size = entry.size_gb or 0.0
        if budget <= 0:
            entry.fits = False
        else:
            entry.fits = (size + 1.5) <= budget if size else (budget >= 8)
        cfg = dict(entry.recommended_config or {})
        ctx = int(cfg.get("ctx_size") or entry.context_size or 32768)
        max_ctx = 8192 if budget < 9 else 16384 if budget < 16 else 32768 if budget < 24 else ctx
        cfg["ctx_size"] = min(ctx, max_ctx)
        if budget <= 0:
            cfg["n_gpu_layers"] = 0
        else:
            cfg.setdefault("n_gpu_layers", -1)
            if size and size + 2.0 > budget:
                cfg["cache_type_k"] = cfg["cache_type_v"] = "q4_0"
            else:
                cfg.setdefault("cache_type_k", "q8_0")
                cfg.setdefault("cache_type_v", "q8_0")
        entry.resolved_config = cfg

    # -- catalogue --------------------------------------------------------
    def _all_entries(self, modality: Optional[str] = None) -> List[ModelEntry]:
        entries: List[ModelEntry] = []
        for binding, (mod, _runtime) in _ZOO_BINDINGS.items():
            if modality and mod != modality:
                continue
            entries.extend(read_binding_zoo(binding))
        for e in entries:
            self._adapt(e)
        return entries

    def list(
        self,
        modality: Optional[str] = None,
        only_fitting: bool = False,
        capabilities: Optional[Iterable[str]] = None,
    ) -> List[ModelEntry]:
        """Return catalogue entries, optionally filtered by modality/fit/capability."""
        entries = self._all_entries(modality)
        if only_fitting:
            entries = [e for e in entries if e.fits]
        if capabilities:
            want = {c.lower() for c in capabilities}
            entries = [e for e in entries if want.issubset({c.lower() for c in e.capabilities})]
        return entries

    def recommend(self, modality: str = "llm") -> Optional[ModelEntry]:
        """Best entry that fits this machine for *modality*.

        Preference: models that fit comfortably, then those with the most useful
        capabilities (tools / vision / reasoning), then the largest sensible
        size (higher quality at the same tier). Falls back to the smallest
        entry when nothing fits so the user still gets *something* runnable.
        """
        candidates = self.list(modality=modality, only_fitting=True)
        if not candidates:
            all_m = self.list(modality=modality)
            if not all_m:
                return None
            return min(all_m, key=lambda e: (e.size_gb or 1e9))

        def _score(e: ModelEntry) -> tuple:
            caps = {c.lower() for c in e.capabilities}
            cap_score = sum(1 for c in ("tools", "vision", "reasoning", "coding") if c in caps)
            return (cap_score, e.size_gb or 0.0)

        return max(candidates, key=_score)

    # -- planning ---------------------------------------------------------
    def plan(self, entry: ModelEntry) -> InstallPlan:
        """Describe what installing *entry* will do, without doing it."""
        if entry.fits is None:
            self._adapt(entry)
        steps: List[Tuple[str, bool]] = []
        if entry.runtime:
            steps.append((f"Ensure runtime ({entry.runtime})", True))
        total = sum(a.size_gb or 0.0 for a in entry.artifacts)
        total += sum(a.size_gb or 0.0 for a in entry.projectors)
        steps.append((f"Download weights (~{total:.1f} GB)", True))
        if entry.projectors:
            steps.append(("Download + bind projector", True))
        steps.append(("Register model profile", True))
        warnings: List[str] = []
        if not entry.fits:
            warnings.append(
                "This model exceeds the detected VRAM/RAM budget; expect heavy CPU offload."
            )
        return InstallPlan(
            entry=entry, steps=steps, total_gb=total,
            min_vram_gb=entry.min_vram_gb, fits=bool(entry.fits), warnings=warnings,
        )

    # -- installing -------------------------------------------------------
    def install(
        self,
        entry: ModelEntry,
        config_map: Optional[Dict[str, str]] = None,
        *,
        install_runtime: bool = True,
        download: bool = True,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> Iterator[dict]:
        """Install *entry*, yielding progress events.

        Events are dicts ``{stage, percent, message, error}``. Stages:
        ``runtime|download|projector|profile|done``. When *config_map* is given
        the two-tier profile/env entries are written into it (so the CLI wizard
        can register the model exactly like the GUI/REST paths).
        """
        def _emit(stage: str, percent: int, message: str, error: Optional[str] = None) -> dict:
            ev = {"stage": stage, "percent": percent, "message": message, "error": error}
            if progress_callback:
                try:
                    progress_callback(ev)
                except Exception:
                    pass
            return ev

        yield _emit("start", 0, f"Installing {entry.title}…")

        # 1) runtime
        if install_runtime and entry.runtime:
            yield _emit("runtime", 10, f"Ensuring runtime '{entry.runtime}'…")
            rt_ok = self._ensure_runtime(entry, config_map)
            if not rt_ok:
                yield _emit("runtime", 10,
                            "Runtime install failed; the model will still be downloaded.",
                            error="runtime_failed")

        # 2) weights (+ projectors)
        if download:
            total_arts = len(entry.artifacts)
            for i, art in enumerate(entry.artifacts, 1):
                yield _emit("download", 10 + int(60 * i / max(total_arts, 1)),
                            f"Downloading {art.filename}…")
                res = self._pull(entry, art, progress_callback)
                if not res.get("status"):
                    yield _emit("download", 10 + int(60 * i / max(total_arts, 1)),
                                f"Download failed: {res.get('message')}", error="download_failed")
                    return
            for proj in entry.projectors:
                yield _emit("projector", 75, f"Downloading projector {proj.filename}…")
                pres = self._pull(entry, proj, progress_callback)
                if pres.get("status"):
                    self._bind_projector(entry, proj)

        # 3) register profile
        if config_map is not None:
            yield _emit("profile", 90, "Registering model profile…")
            self._register_profile(config_map, entry)

        yield _emit("done", 100, f"{entry.title} installed.")

    # -- internal steps ---------------------------------------------------
    def _ensure_runtime(self, entry: ModelEntry, config_map: Optional[Dict[str, str]]) -> bool:
        try:
            if entry.runtime == "llama_cpp":
                from lollms_client.lollms_config_simple import _install_llama_runtime
                models_path = Path.home() / ".lollms" / "data" / "models" / "llama_cpp_models"
                return bool(_install_llama_runtime(models_path))
            if entry.runtime == "sd_cpp":
                from lollms_client.lollms_config_simple import _install_sdcpp_runtime
                models_path = Path.home() / ".lollms" / "data" / "models" / "tti_models" / "sd_cpp"
                return bool(_install_sdcpp_runtime(models_path))
        except Exception:
            return False
        return True

    def _pull(self, entry: ModelEntry, art: Artifact,
              progress_callback: Optional[Callable[[dict], None]]) -> dict:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as e:
            return {"status": False, "message": f"huggingface_hub unavailable: {e}"}
        models_dir = self._models_dir_for(entry)
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            path = hf_hub_download(
                repo_id=art.repo,
                filename=art.filename,
                local_dir=str(models_dir),
            )
            self._flatten(models_dir, Path(path))
            return {"status": True, "path": str(path)}
        except Exception as e:
            return {"status": False, "message": str(e)}

    @staticmethod
    def _flatten(models_dir: Path, downloaded: Path) -> Path:
        if not downloaded.exists() or downloaded.parent == models_dir:
            return downloaded
        dest = models_dir / downloaded.name
        try:
            import shutil
            if not dest.exists():
                shutil.move(str(downloaded), str(dest))
            return dest
        except Exception:
            return downloaded

    def _models_dir_for(self, entry: ModelEntry) -> Path:
        base = Path.home() / ".lollms" / "data" / "models"
        if entry.modality == "llm":
            return base / "llama_cpp_models"
        if entry.modality == "tti":
            return base / "tti_models" / "sd_cpp"
        return base / f"{entry.modality}_models" / entry.binding

    def _bind_projector(self, entry: ModelEntry, proj: Artifact) -> None:
        # Vision projectors are bound by filename convention / registry; the
        # binding's own download path handles this in llama_cpp. Here we keep a
        # best-effort registry entry keyed by weights basename.
        try:
            models_dir = self._models_dir_for(entry)
            reg = models_dir / "multimodal_bindings.yaml"
            data = {}
            if reg.exists():
                data = yaml.safe_load(reg.read_text(encoding="utf-8")) or {}
            weights_name = Path(entry.artifacts[0].filename).name if entry.artifacts else ""
            if weights_name:
                data[weights_name] = Path(proj.filename).name
                reg.write_text(yaml.safe_dump(data), encoding="utf-8")
        except Exception:
            pass

    def _register_profile(self, config_map: Dict[str, str], entry: ModelEntry) -> None:
        """Write two-tier env keys for the installed model into *config_map*."""
        mod = entry.modality.upper()
        b_prefix = f"{mod}_BINDINGS_MASTER_"
        p_prefix = f"{mod}_PROFILES_MASTER_"
        cfg = entry.resolved_config or {}
        if entry.modality == "llm":
            config_map[b_prefix + "BINDING_NAME"] = "llama_cpp_server"
            config_map[b_prefix + "MODELS_PATH"] = str(self._models_dir_for(entry))
            config_map[b_prefix + "MAX_ACTIVE_MODELS"] = "1"
        elif entry.modality == "tti":
            config_map[b_prefix + "BINDING_NAME"] = "sdcpp"
            config_map[b_prefix + "MODELS_PATH"] = str(self._models_dir_for(entry))
        config_map[p_prefix + "BINDING_ALIAS"] = "master"
        if entry.artifacts:
            config_map[p_prefix + "MODEL_NAME"] = Path(entry.artifacts[0].filename).name
        if cfg.get("ctx_size"):
            config_map[p_prefix + "CTX_SIZE"] = str(cfg["ctx_size"])
        if cfg.get("n_gpu_layers") is not None:
            config_map[p_prefix + "N_GPU_LAYERS"] = str(cfg["n_gpu_layers"])
        config_map[p_prefix + "IS_DEFAULT"] = "true"
        config_map[p_prefix + "VISION_ENABLED"] = "true" if "vision" in entry.capabilities else "false"
        config_map[f"{mod}_ACTIVE_PROFILE"] = "master"
