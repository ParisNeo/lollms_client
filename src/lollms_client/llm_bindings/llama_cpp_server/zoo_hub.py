
"""Hugging Face-driven refresh of the llama.cpp model zoo.

The curated ``zoo.yaml`` next to this module is the offline catalogue. This
module adds a *live* discovery path: it scouts the Hugging Face organisation
of a handful of **trusted GGUF provider families** (unsloth, bartowski,
mistralai, ggml-org, …), keeps only repositories that actually ship
llama.cpp-compatible GGUF quantizations, and merges the result back into the
catalogue while preserving curated metadata (descriptions, recommended
configs, vision projectors).

The catalogue is deliberately *optionally structured*: every model may carry a
``maintainer`` (the provider family that publishes/serves it) and a
``family`` (the base model lineage), which :func:`build_zoo_tree` turns into a
``maintainers → families → models → quants`` tree for UIs and CLIs. Entries
without those fields fall back to values derived from the repository id, so
old catalogues stay valid.

Nothing here imports a heavy ML stack: ``huggingface_hub`` is imported lazily
so the binding remains importable in a minimal install.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import yaml

Progress = Callable[[dict], None]


# ─────────────────────────────────────────────────────────────────────────────
# Trusted provider families
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TrustedFamily:
    """A trusted GGUF provider family scouted on Hugging Face.

    ``orgs`` are the Hugging Face organisations/accounts whose repositories are
    scanned; ``repo_patterns`` optionally narrow that list with glob-style
    regular expressions against the repository name (the part after ``/``).
    """

    key: str
    label: str
    orgs: Tuple[str, ...]
    repo_patterns: Tuple[str, ...] = ()
    description: str = ""

    def matches_repo(self, repo_id: str) -> bool:
        org, _, name = repo_id.partition("/")
        if org not in self.orgs:
            return False
        if not self.repo_patterns:
            return True
        return any(re.fullmatch(p, name, flags=re.IGNORECASE) for p in self.repo_patterns)


GENERIC_GGUF_PATTERNS = (
    r".*-GGUF",
    r".*gguf.*",
)

# Ordered by trust/preference — the first match wins when a repository could
# belong to more than one family.
TRUSTED_FAMILIES: Tuple[TrustedFamily, ...] = (
    TrustedFamily(
        key="unsloth",
        label="Unsloth",
        orgs=("unsloth",),
        repo_patterns=GENERIC_GGUF_PATTERNS,
        description="Unsloth dynamic (UD-*) quantizations with optional vision projectors.",
    ),
    TrustedFamily(
        key="bartowski",
        label="Bartowski",
        orgs=("bartowski",),
        repo_patterns=GENERIC_GGUF_PATTERNS,
        description="Bartowski's broad catalogue of GGUF server-ready quantizations.",
    ),
    TrustedFamily(
        key="mistralai",
        label="Mistral AI",
        orgs=("mistralai",),
        repo_patterns=GENERIC_GGUF_PATTERNS,
        description="Official Mistral AI GGUF releases (Magistral, Devstral, Ministral…).",
    ),
    TrustedFamily(
        key="ggml-org",
        label="ggml-org",
        orgs=("ggml-org", "ggerganov"),
        repo_patterns=GENERIC_GGUF_PATTERNS,
        description="llama.cpp upstream demo/reference GGUF repositories.",
    ),
)

_FAMILY_BY_KEY: Dict[str, TrustedFamily] = {f.key: f for f in TRUSTED_FAMILIES}


def list_trusted_families() -> List[Dict[str, Any]]:
    """Return the trusted families as plain JSON-friendly dicts."""
    return [
        {
            "key": f.key,
            "label": f.label,
            "orgs": list(f.orgs),
            "repo_patterns": list(f.repo_patterns),
            "description": f.description,
        }
        for f in TRUSTED_FAMILIES
    ]


def get_family(key: str) -> Optional[TrustedFamily]:
    return _FAMILY_BY_KEY.get(str(key or "").strip().lower())


def family_for_repo(repo_id: str) -> Optional[TrustedFamily]:
    """Return the trusted family that owns ``repo_id`` (or ``None``)."""
    for fam in TRUSTED_FAMILIES:
        if fam.matches_repo(repo_id):
            return fam
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Quantization classification
# ─────────────────────────────────────────────────────────────────────────────

# llama.cpp quant labels, most specific first. The Unsloth UD- prefix is
# stripped before matching so `UD-Q4_K_XL` and `Q4_K_XL` both classify.
_QUANT_RE = re.compile(
    r"(?P<quant>"
    r"(?:UD-)?(?:MXFP4|IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|F16|F32|BF16|FP16|FP32)"
    r")",
    flags=re.IGNORECASE,
)

_SPLIT_SHARD_RE = re.compile(
    r"^(?P<base>.*)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$",
    flags=re.IGNORECASE,
)


def is_gguf(name: str) -> bool:
    return name.lower().endswith(".gguf")


def is_mmproj(name: str) -> bool:
    return "mmproj" in Path(name).name.lower() and is_gguf(name)


def classify_quant(filename: str) -> Optional[str]:
    """Extract a canonical quantization label from a GGUF filename.

    Returns the matched label (e.g. ``UD-Q4_K_XL``, ``Q8_0``, ``F16``) or
    ``None`` when the filename carries no recognizable quantization marker.
    """
    stem = Path(filename).stem
    match = _QUANT_RE.search(stem)
    if not match:
        return None
    return match.group("quant").upper().replace("UD-", "UD-")


def split_shard_info(filename: str) -> Optional[Tuple[str, int, int]]:
    """Return ``(base, index, total)`` when ``filename`` is a split shard."""
    match = _SPLIT_SHARD_RE.match(Path(filename).name)
    if not match:
        return None
    return match.group("base"), int(match.group("idx")), int(match.group("total"))


# ─────────────────────────────────────────────────────────────────────────────
# Hugging Face scouting
# ─────────────────────────────────────────────────────────────────────────────

def _emit(progress: Optional[Progress], payload: dict) -> None:
    if not progress:
        return
    try:
        progress(payload)
    except TypeError:  # pragma: no cover - callers may pass a 1-arg callback
        progress(payload.get("message", ""))  # type: ignore[call-arg]


def _sibling_size(info: Any, path: str) -> float:
    """Return the size of ``path`` in the repo (GB) when the API exposes it."""
    try:
        for sib in getattr(info, "siblings", None) or []:
            if getattr(sib, "rfilename", None) != path:
                continue
            size = getattr(sib, "size", None)
            if size:
                return round(float(size) / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


def _collect_quants(repo_files: Iterable[str], info: Any = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a repository's file list into quant variants and mmproj files.

    Split GGUF shards (``*-00001-of-0000N.gguf``) collapse into a single
    variant pointing at the first shard — the exact shape ``pull_model``
    expects — and their sizes are summed.
    """
    variants: Dict[str, Dict[str, Any]] = {}
    mmproj: List[Dict[str, Any]] = []

    files = [str(f) for f in repo_files if isinstance(f, str)]
    for path in files:
        name = Path(path).name
        if is_mmproj(name):
            mmproj.append(
                {
                    "file": path,
                    "size_gb": _sibling_size(info, path) or None,
                    "notes": "vision/multimodal projector",
                }
            )
            continue
        if not is_gguf(name):
            continue
        quant = classify_quant(name)
        if not quant:
            continue

        shard = split_shard_info(name)
        if shard:
            base, _index, _total = shard
            key = f"{Path(path).parent}/{base}" if Path(path).parent != Path(".") else base
            entry = variants.setdefault(
                key,
                {
                    "file": path,
                    "quant": quant,
                    "size_gb": 0.0,
                    "shards": 0,
                },
            )
            entry["size_gb"] = round(float(entry["size_gb"]) + _sibling_size(info, path), 2)
            entry["shards"] = int(entry["shards"]) + 1
            if shard[1] == 1:
                entry["file"] = path
            continue

        variants.setdefault(
            f"{Path(path).parent}/{path}" if Path(path).parent != Path(".") else path,
            {
                "file": path,
                "quant": quant,
                "size_gb": _sibling_size(info, path) or None,
                "shards": 1,
            },
        )

    ordered = [_clean_artifact(variant) for variant in variants.values()]
    ordered.sort(
        key=lambda v: (
            v.get("size_gb") is None,
            str(v.get("quant") or ""),
            str(v.get("file") or ""),
        )
    )
    mmproj = sorted(
        (_clean_artifact(mp) for mp in mmproj),
        key=lambda m: str(m.get("file") or ""),
    )
    return ordered, mmproj


def _clean_artifact(artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal fields (``shards``) and empty sizes from a zoo artifact.

    ``shards`` is an internal aggregation counter — ``pull_model`` derives the
    shard count from the filename — and a ``None`` size is simply omitted so
    the YAML stays free of ``size_gb: null`` noise.
    """
    cleaned = {k: val for k, val in artifact.items() if k != "shards"}
    if not cleaned.get("size_gb"):
        cleaned.pop("size_gb", None)
    return cleaned


def _model_id_from_repo(repo_id: str) -> str:
    return repo_id.strip()


def _display_name(repo_id: str) -> str:
    name = repo_id.partition("/")[2] or repo_id
    name = re.sub(r"-GGUF$", "", name, flags=re.IGNORECASE)
    return name.replace("_", " ").strip() or repo_id


def _is_compatible(variants: List[Dict[str, Any]]) -> bool:
    """A repository is llama.cpp-compatible when it ships quantized GGUF files."""
    return any(v.get("file") and v.get("quant") for v in variants)


def scout_family(
    family: TrustedFamily,
    token: Optional[str] = None,
    max_repos: int = 60,
    progress: Optional[Progress] = None,
) -> List[Dict[str, Any]]:
    """Scout one trusted family on Hugging Face for compatible GGUF models.

    Returns a list of zoo entries (``{"repo", "maintainer", "family", "name",
    "variants", "mmproj_files", ...}``). Repositories without recognizable GGUF
    quantizations are silently skipped so the resulting catalogue only contains
    models llama.cpp can actually run.
    """
    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # pragma: no cover - optional dependency
        _emit(progress, {"status": "error", "message": f"huggingface_hub unavailable: {exc}"})
        return []

    api = HfApi(token=token or None)
    found: Dict[str, Dict[str, Any]] = {}

    for org in family.orgs:
        _emit(progress, {"status": "scouting", "message": f"Scanning {org} repositories…"})
        try:
            repos = list(api.list_models(author=org, limit=max_repos, sort="lastModified"))
        except Exception as exc:
            _emit(progress, {"status": "warning", "message": f"Could not list {org}: {exc}"})
            continue

        for repo in repos:
            repo_id = getattr(repo, "modelId", None) or getattr(repo, "id", None)
            if not repo_id or not family.matches_repo(repo_id):
                continue
            try:
                info = api.model_info(repo_id, files_metadata=True)
                siblings = [s.rfilename for s in (getattr(info, "siblings", None) or [])]
            except Exception as exc:
                _emit(progress, {"status": "warning", "message": f"Skipping {repo_id}: {exc}"})
                continue

            variants, mmproj = _collect_quants(siblings, info)
            if not _is_compatible(variants):
                continue

            entry: Dict[str, Any] = {
                "name": _display_name(repo_id),
                "repo": repo_id,
                "maintainer": family.key,
                "family": _family_lineage(repo_id),
                "description": "",
                "tags": sorted({family.key, "gguf", "llama.cpp"}),
                "variants": variants,
                "source": "huggingface",
            }
            if mmproj:
                entry["mmproj_files"] = mmproj
            found[repo_id] = entry
            _emit(
                progress,
                {
                    "status": "found",
                    "message": f"{repo_id}: {len(variants)} quant(s)",
                    "repo": repo_id,
                    "quants": len(variants),
                },
            )

    return list(found.values())


def _family_lineage(repo_id: str) -> str:
    """Best-effort base-model family label derived from a repository id.

    ``unsloth/Qwen3.5-9B-GGUF`` → ``qwen3.5-9b``; ``bartowski/Llama-3.2-3B-Instruct-GGUF``
    → ``llama-3.2-3b-instruct``. Used only when no explicit ``family`` is set.
    """
    name = repo_id.partition("/")[2] or repo_id
    name = re.sub(r"-GGUF$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"^(?:UD-)?", "", name)
    return name.lower().strip("-_. ") or repo_id.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Structured tree
# ─────────────────────────────────────────────────────────────────────────────

def _entry_maintainer(model_id: str, entry: Dict[str, Any]) -> str:
    if entry.get("maintainer"):
        return str(entry["maintainer"])
    fam = family_for_repo(model_id)
    if fam:
        return fam.key
    org = model_id.partition("/")[0]
    return org or "unknown"


def _entry_family(model_id: str, entry: Dict[str, Any]) -> str:
    if entry.get("family"):
        return str(entry["family"])
    return _family_lineage(model_id)


def build_zoo_tree(catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a flat zoo mapping into a ``maintainer → family → model → quants`` tree.

    The returned structure is JSON-friendly and designed for UIs/CLIs::

        {
          "maintainers": {
            "unsloth": {
              "label": "Unsloth",
              "families": {
                "qwen3.5-9b": {
                  "models": {
                    "unsloth/Qwen3.5-9B-GGUF": {
                      "name": ...,
                      "repo": ...,
                      "quants": [{"file": ..., "quant": ..., "size_gb": ...}],
                      ...
                    }
                  }
                }
              }
            }
          }
        }
    """
    models = catalog.get("models", {}) if isinstance(catalog, dict) else {}
    tree: Dict[str, Dict[str, Any]] = {}

    if isinstance(models, dict):
        for model_id, entry in models.items():
            if not isinstance(entry, dict):
                continue
            maintainer = _entry_maintainer(model_id, entry)
            family = _entry_family(model_id, entry)
            fam_meta = get_family(maintainer)
            maint_node = tree.setdefault(
                maintainer,
                {
                    "label": fam_meta.label if fam_meta else maintainer,
                    "description": fam_meta.description if fam_meta else "",
                    "families": {},
                },
            )
            family_node = maint_node["families"].setdefault(family, {"models": {}})
            variants = entry.get("variants") or []
            quants = [
                {
                    "file": v.get("file"),
                    "quant": v.get("quant"),
                    "size_gb": v.get("size_gb"),
                    "notes": v.get("notes"),
                }
                for v in variants
                if isinstance(v, dict)
            ]
            family_node["models"][model_id] = {
                "name": entry.get("name") or model_id,
                "repo": entry.get("repo") or model_id,
                "description": entry.get("description") or "",
                "context_size": entry.get("context_size"),
                "tags": entry.get("tags") or [],
                "maintainer": maintainer,
                "family": family,
                "quants": quants,
                "mmproj_files": [
                    mp.get("file") for mp in (entry.get("mmproj_files") or []) if isinstance(mp, dict) and mp.get("file")
                ],
            }

    return {"maintainers": tree}


# ─────────────────────────────────────────────────────────────────────────────
# Refresh / merge
# ─────────────────────────────────────────────────────────────────────────────

def _merge_variants(
    curated: List[Dict[str, Any]], discovered: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Merge discovered quants into a curated variant list, curated first.

    Curated entries keep their notes/sizes; any quant whose ``file`` is unknown
    to the curated list is appended. Order is deterministic.
    """
    seen = {str(v.get("file")) for v in curated if isinstance(v, dict) and v.get("file")}
    merged = [dict(v) for v in curated if isinstance(v, dict)]
    for v in discovered:
        if str(v.get("file")) in seen:
            continue
        merged.append(dict(v))
        seen.add(str(v.get("file")))
    return merged


def refresh_zoo(
    existing: Dict[str, Any],
    family_keys: Optional[List[str]] = None,
    token: Optional[str] = None,
    max_repos: int = 60,
    progress: Optional[Progress] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Scout trusted families and merge the result into an existing catalogue.

    Args:
        existing: The parsed ``zoo.yaml`` mapping (``{"models": {...}}``).
        family_keys: Trusted family keys to scout (default: all trusted families).
        token: Optional Hugging Face token.
        max_repos: Upper bound of repositories per organisation.
        progress: Optional progress callback.

    Returns:
        ``(new_catalog, stats)`` where ``new_catalog`` is a fresh mapping ready
        to be written back to ``zoo.yaml`` and ``stats`` summarises the refresh
        (``families``, ``discovered``, ``added``, ``updated``, ``skipped``).
    """
    catalog = dict(existing or {})
    models: Dict[str, Any] = dict(catalog.get("models") or {})

    # Backfill structured metadata on curated entries first (idempotent).
    for model_id, entry in list(models.items()):
        if not isinstance(entry, dict):
            continue
        entry.setdefault("maintainer", _entry_maintainer(model_id, entry))
        entry.setdefault("family", _entry_family(model_id, entry))
        models[model_id] = entry

    if family_keys is None:
        family_keys = [f.key for f in TRUSTED_FAMILIES]
    keys = [str(k).strip().lower() for k in family_keys]
    families = [get_family(k) for k in keys]
    families = [f for f in families if f is not None]

    stats = {
        "families": [f.key for f in families],
        "discovered": 0,
        "added": 0,
        "updated": 0,
        "skipped": [],
    }

    for fam in families:
        _emit(progress, {"status": "family", "message": f"Scouting family '{fam.label}'"})
        discovered = scout_family(fam, token=token, max_repos=max_repos, progress=progress)
        stats["discovered"] += len(discovered)

        for entry in discovered:
            repo_id = entry.get("repo")
            if not repo_id:
                continue
            current = models.get(repo_id)
            if isinstance(current, dict):
                current["variants"] = _merge_variants(
                    current.get("variants") or [], entry.get("variants") or []
                )
                current.setdefault("maintainer", entry.get("maintainer"))
                current.setdefault("family", entry.get("family"))
                if entry.get("mmproj_files") and not current.get("mmproj_files"):
                    current["mmproj_files"] = entry["mmproj_files"]
                models[repo_id] = current
                stats["updated"] += 1
            else:
                models[repo_id] = entry
                stats["added"] += 1

    catalog["models"] = models
    catalog["maintainers"] = list_trusted_families()
    return catalog, stats


def write_zoo_yaml(zoo_path: Path, catalog: Dict[str, Any]) -> Path:
    """Persist ``catalog`` to ``zoo_path`` (UTF-8 YAML, deterministic order)."""
    zoo_path = Path(zoo_path)
    zoo_path.parent.mkdir(parents=True, exist_ok=True)
    zoo_path.write_text(
        yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    return zoo_path
