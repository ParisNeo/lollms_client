
"""Per-drone workspace layout — one `.lollms/` root for every drone.

Every LoLLMs drone app (lollms-code, lollms-shell, lollms-bot, lollms-forge,
lollms-app-builder) stores its project-local state under a **single** hidden folder:

    <workspace>/.lollms/<drone>/

That way a project only needs ONE `.lollms` entry in `.gitignore` to keep every
drone's state out of version control, and the user's tree shows one dot-folder
instead of one per app.

The sub-workspace (``<workspace>/.lollms/<drone>/sub_workspace/``) is where a
drone can import reference material — documentation, code snippets, project
skills — that is **not** always visible to the model: files start unloaded and
are pulled into context on demand (progressive disclosure).

Legacy folders (``.lollms_code``, ``.lollms-bot``, ``.lollms-shell``,
``.lollms_forge``, ``.lollms_app_builder``) are recognised and migrated in
place by :func:`migrate_legacy_drone_dirs` so no existing project loses state.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

#: The single hidden root keeping every drone's files.
DRONE_ROOT_DIR_NAME = ".lollms"

#: Legacy drone folder names → the drone id they belong to.
LEGACY_DRONE_DIRS: Dict[str, str] = {
    ".lollms_code": "lollms_code",
    ".lollms-bot": "lollms_bot",
    ".lollms-shell": "lollms_shell",
    ".lollms_forge": "lollms_forge",
    ".lollms_app_builder": "lollms_app_builder",
}

#: Drone ids that own a per-project workspace.
DRONE_IDS = (
    "lollms_code",
    "lollms_shell",
    "lollms_bot",
    "lollms_forge",
    "lollms_app_builder",
)


def drone_root(workspace_path: Union[str, Path]) -> Path:
    """``<workspace>/.lollms`` — the single hidden root for every drone."""
    return Path(workspace_path).resolve() / DRONE_ROOT_DIR_NAME


def drone_home(workspace_path: Union[str, Path], drone: str = "lollms_code") -> Path:
    """``<workspace>/.lollms/<drone>`` — one drone's project-local state folder."""
    return drone_root(workspace_path) / drone


def sub_workspace_dir(workspace_path: Union[str, Path], drone: str = "lollms_code") -> Path:
    """``<workspace>/.lollms/<drone>/sub_workspace`` — on-demand reference store."""
    return drone_home(workspace_path, drone) / "sub_workspace"


def migrate_legacy_drone_dirs(workspace_path: Union[str, Path]) -> List[str]:
    """Move legacy drone folders into the unified ``.lollms/`` root.

    For each legacy folder that exists (``.lollms_code``, ``.lollms-bot``, …),
    its contents are merged into ``<workspace>/.lollms/<drone>``. An empty
    legacy directory is removed afterwards. Existing files in the destination
    are never overwritten. Returns the list of drone ids that were migrated.

    Failures are swallowed (best-effort): a locked file must never crash an app
    start-up — the legacy folder simply stays where it is.
    """
    ws = Path(workspace_path).resolve()
    migrated: List[str] = []
    for legacy_name, drone in LEGACY_DRONE_DIRS.items():
        legacy_dir = ws / legacy_name
        if not legacy_dir.is_dir():
            continue
        target = ws / DRONE_ROOT_DIR_NAME / drone
        try:
            target.mkdir(parents=True, exist_ok=True)
            copied_all = True
            for item in legacy_dir.iterdir():
                dest = target / item.name
                if dest.exists():
                    # destination already has this name — keep both, do not clobber
                    copied_all = False
                    continue
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
                # the source item is fully copied — remove it so the old folder can retire
                try:
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                except Exception:
                    copied_all = False
            if copied_all:
                try:
                    legacy_dir.rmdir()
                except Exception:
                    pass
            migrated.append(drone)
        except Exception:
            continue
    return migrated


# ─────────────────────────────────────────────────────────────────────────────
# Sub-workspace manager (shared by every drone)
# ─────────────────────────────────────────────────────────────────────────────

_EXPLICIT_BINARY_EXTS = {
    ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls", ".parquet",
    ".docx", ".pptx", ".odt", ".pdf", ".epub",
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tiff", ".tif", ".ico",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".xz", ".bz2", ".zst",
    ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".gguf", ".pkl", ".pickle", ".joblib",
    ".npy", ".npz", ".msgpack", ".pb", ".tflite", ".mlmodel",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac",
    ".mp4", ".avi", ".mov", ".webm", ".mkv",
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe",
}

_IGNORED_NAMES = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".DS_Store"}


class SubWorkspaceManager:
    """Manages the on-demand reference sub-workspace of one drone.

    Layout: ``<workspace>/.lollms/<drone>/sub_workspace`` with a sibling
    ``sub_workspace_state.json`` recording which files are *loaded* into
    context. Files start **unloaded** (not visible to the model) and are
    loaded on demand — the progressive-disclosure contract.
    """

    def __init__(self, workspace_path: Union[str, Path], drone: str = "lollms_code"):
        self.workspace_path = Path(workspace_path).resolve()
        self.drone = drone
        self.sandbox_dir = drone_home(self.workspace_path, drone)
        self.sub_ws_dir = self.sandbox_dir / "sub_workspace"
        self.state_file = self.sandbox_dir / "sub_workspace_state.json"
        self.ensure_dirs()

    # ── dirs / state ────────────────────────────────────────────────────
    def ensure_dirs(self) -> None:
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.sub_ws_dir.mkdir(parents=True, exist_ok=True)

    def _load_state(self) -> Dict[str, Any]:
        if not self.state_file.exists():
            return {"loaded_files": []}
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return {"loaded_files": []}

    def _save_state(self, state: Dict[str, Any]) -> None:
        try:
            self.state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_loaded_files(self) -> Set[str]:
        return set(self._load_state().get("loaded_files", []))

    def has_files(self) -> bool:
        if not self.sub_ws_dir.exists():
            return False
        return any(f.is_file() and not self._is_ignored(f) for f in self.sub_ws_dir.rglob("*"))

    def _is_ignored(self, p: Path) -> bool:
        try:
            parts = p.relative_to(self.sub_ws_dir).parts
        except ValueError:
            parts = p.parts
        for part in parts:
            if part in _IGNORED_NAMES:
                return True
            if part.startswith(".") and part not in (".", ".."):
                return True
        return False

    # ── listing ─────────────────────────────────────────────────────────
    def list_files(self, query: str = "") -> List[Dict[str, Any]]:
        self.ensure_dirs()
        loaded_set = self.get_loaded_files()
        records: List[Dict[str, Any]] = []
        q = query.lower().strip()
        for f in sorted(self.sub_ws_dir.rglob("*")):
            if not f.is_file() or self._is_ignored(f):
                continue
            rel_str = str(f.relative_to(self.sub_ws_dir)).replace("\\", "/")
            if q and q not in rel_str.lower() and q not in f.name.lower():
                continue
            try:
                size = f.stat().st_size
                mtime = f.stat().st_mtime
            except OSError:
                size, mtime = 0, 0.0
            records.append(
                {
                    "rel_path": rel_str,
                    "name": f.name,
                    "size": size,
                    "mtime": mtime,
                    "is_loaded": rel_str in loaded_set,
                    "is_binary": self.is_binary_file(f),
                    "full_path": str(f.resolve()),
                }
            )
        return records

    @staticmethod
    def is_binary_file(p: Path) -> bool:
        if not p.exists() or not p.is_file():
            return False
        if p.suffix.lower() in _EXPLICIT_BINARY_EXTS:
            return True
        try:
            with open(p, "rb") as f:
                return b"\x00" in f.read(4096)
        except Exception:
            return True

    # ── importing / saving ──────────────────────────────────────────────
    def _clean_rel(self, rel_path: str) -> str:
        clean = rel_path.replace("\\", "/").strip().lstrip("/")
        if clean.startswith("sub_workspace/"):
            clean = clean[len("sub_workspace/") :]
        return clean

    def _safe_target(self, rel_path: str) -> Path:
        clean = self._clean_rel(rel_path)
        target = (self.sub_ws_dir / clean).resolve()
        root = self.sub_ws_dir.resolve()
        if target != root and root not in target.parents:
            raise PermissionError(f"Path traversal blocked for destination: '{rel_path}'")
        return target

    def save_text_file(self, rel_path: str, content: str) -> Path:
        self.ensure_dirs()
        clean = self._clean_rel(rel_path) or "reference.md"
        target = self._safe_target(clean)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def import_file(self, src: Union[str, Path], dest_rel: Optional[str] = None) -> Path:
        self.ensure_dirs()
        src_path = Path(src).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Source path not found: {src}")
        if src_path.is_dir():
            imported = self.import_folder(src_path, dest_rel)
            return imported[0] if imported else (self.sub_ws_dir / (dest_rel or src_path.name))
        rel = dest_rel.replace("\\", "/").lstrip("/") if dest_rel else src_path.name
        dest_path = self._safe_target(rel)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src_path), str(dest_path))
        return dest_path

    def import_folder(self, src: Union[str, Path], dest_rel: Optional[str] = None) -> List[Path]:
        self.ensure_dirs()
        src_dir = Path(src).resolve()
        if not src_dir.exists() or not src_dir.is_dir():
            raise NotADirectoryError(f"Source folder not found: {src}")
        rel_base = dest_rel.replace("\\", "/").lstrip("/") if dest_rel else src_dir.name
        target_base = self._safe_target(rel_base)
        target_base.mkdir(parents=True, exist_ok=True)
        imported: List[Path] = []
        for cur, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in _IGNORED_NAMES and not d.startswith(".")]
            for fname in files:
                if fname.startswith("."):
                    continue
                fp = Path(cur) / fname
                rel = fp.relative_to(src_dir)
                dest_file = target_base / rel
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(fp), str(dest_file))
                imported.append(dest_file)
        return imported

    # ── load / unload ───────────────────────────────────────────────────
    def load_file(self, rel_path: str) -> bool:
        clean = self._clean_rel(rel_path)
        target = self.sub_ws_dir / clean
        if not target.exists() or not target.is_file():
            return False
        state = self._load_state()
        loaded = set(state.get("loaded_files", []))
        loaded.add(clean)
        state["loaded_files"] = sorted(loaded)
        self._save_state(state)
        return True

    def unload_file(self, rel_path: str) -> bool:
        clean = self._clean_rel(rel_path)
        state = self._load_state()
        loaded = set(state.get("loaded_files", []))
        if clean not in loaded:
            return False
        loaded.remove(clean)
        state["loaded_files"] = sorted(loaded)
        self._save_state(state)
        return True

    def load_all(self) -> int:
        files = self.list_files()
        state = self._load_state()
        all_rels = [f["rel_path"] for f in files]
        state["loaded_files"] = sorted(all_rels)
        self._save_state(state)
        return len(all_rels)

    def unload_all(self) -> int:
        state = self._load_state()
        count = len(state.get("loaded_files", []))
        state["loaded_files"] = []
        self._save_state(state)
        return count

    def peek_file(self, rel_path: str, max_chars: int = 40000) -> str:
        clean = self._clean_rel(rel_path)
        try:
            target = self._safe_target(clean)
        except PermissionError:
            return f"[Error: reference path '{rel_path}' is outside the sub-workspace.]"
        if not target.exists() or not target.is_file():
            return f"[Error: Reference file '{rel_path}' not found on disk.]"
        if self.is_binary_file(target):
            size = target.stat().st_size
            return (
                f"[Non-textual reference file: {clean} ({size:,} bytes). "
                f"Raw binary content is withheld to protect the context window.]"
            )
        try:
            content = target.read_text(encoding="utf-8", errors="ignore")
            if len(content) > max_chars:
                return content[:max_chars] + f"\n... [truncated, {len(content) - max_chars:,} more chars]"
            return content
        except Exception as exc:
            return f"[Error reading reference file '{rel_path}': {exc}]"

    def remove_path(self, rel_path: str) -> bool:
        clean = self._clean_rel(rel_path)
        try:
            target = self._safe_target(clean)
        except PermissionError:
            return False
        if target.is_file():
            target.unlink()
            self.unload_file(clean)
            return True
        if target.is_dir():
            shutil.rmtree(str(target))
            state = self._load_state()
            loaded = [p for p in state.get("loaded_files", []) if not p.startswith(clean + "/") and p != clean]
            state["loaded_files"] = loaded
            self._save_state(state)
            return True
        return False

    # ── prompt block ────────────────────────────────────────────────────
    def build_context_block(self, client: Optional[Any] = None) -> str:
        files = self.list_files()
        if not files:
            return ""
        loaded_set = self.get_loaded_files()
        rel_root = f"sub_workspace/"
        lines = [
            "=== SUB-WORKSPACE (REFERENCE & DOCUMENTATION) ===",
            f"The following reference materials are available in `.lollms/{self.drone}/sub_workspace/`.",
            "These are external documentation, guidelines, or reference code for your task.",
            f"Use `<unlock_file>{rel_root}<path></unlock_file>` to load a file into [C] context.",
            f"Use `<lock_file>{rel_root}<path></lock_file>` to unload a file when finished.",
            "",
            "## Reference Files Index:",
        ]
        for f in files:
            rel = f["rel_path"]
            marker = "[C]" if rel in loaded_set else "[U]"
            size_kb = f["size"] / 1024.0
            bin_tag = " (binary)" if f["is_binary"] else ""
            lines.append(f"- {marker} {rel_root}{rel} ({size_kb:.1f} KB){bin_tag}")

        loaded_parts = []
        for rel in sorted(loaded_set):
            target = self.sub_ws_dir / rel
            if target.exists() and target.is_file():
                content = self.peek_file(rel, max_chars=30000)
                loaded_parts.append(
                    f"--- Reference File: {rel_root}{rel} ---\n{content}\n--- End Reference File: {rel_root}{rel} ---"
                )
        if loaded_parts:
            lines.append("\n## Loaded Reference Contents [C]:")
            lines.extend(loaded_parts)
        lines.append("=== END SUB-WORKSPACE ===")
        return "\n".join(lines)
