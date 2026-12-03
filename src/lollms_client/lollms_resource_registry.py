
"""Cross-process, file-backed registry of resident local models.

The :class:`~lollms_client.lollms_resource_manager.ResourceManager` is a
*process-wide* singleton. In a multi-worker deployment (e.g. a FastAPI WebUI
running ``uvicorn --workers 4``) each worker has its own manager and cannot see
the models loaded by its peers — so each believes the GPU is free.

This module closes that gap without requiring any change in the host app. Every
worker appends a small JSON record to a single file on the shared
``lollms_data_folder``. Any worker can then read *all* processes' resident
models and reclaim memory across process boundaries by hitting the owning
daemon's HTTP ``/unload`` endpoint (the shared daemons already expose one).

Design constraints
------------------
* **File-locked & atomic.** Writes go through a ``FileLock`` + temp-file rename
  so concurrent workers never corrupt the registry.
* **Self-healing.** Entries whose owning PID no longer exists are pruned on
  every read (workers restart; PIDs get reused).
* **Best-effort.** Every operation degrades to a no-op on failure; the registry
  can never crash a generation/transcription call.
* **Release-only.** The registry records and signals; it never loads a model.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:  # psutil is a hard dep of most bindings; degrade if truly absent.
    import psutil
except Exception:  # pragma: no cover - exercised only on stripped installs
    psutil = None  # type: ignore[assignment]

try:
    from filelock import FileLock
except Exception:  # pragma: no cover
    FileLock = None  # type: ignore[assignment]


_REGISTRY_FILENAME = ".resource_registry.json"
_LOCK_FILENAME = ".resource_registry.lock"


@dataclass
class RegistryEntry:
    """One resident-model record shared across worker processes."""

    name: str                       # binding registration name
    pid: int                        # owning process id
    priority: int                   # PRIORITY_* keep-value
    port: Optional[int] = None      # daemon port (for HTTP-triggered eviction)
    device: str = "unknown"         # "cuda" / "cpu" / ...
    estimated_bytes: int = 0        # self-estimated resident size
    loaded: bool = False            # is a model currently resident?
    last_used: float = field(default_factory=time.time)
    unload_endpoint: Optional[str] = None  # e.g. "/unload" or "/unload_model"
    gpu_free: Optional[int] = None  # process-wide CUDA telemetry (diagnostic)
    gpu_total: Optional[int] = None

    def is_owner_alive(self) -> bool:
        """True when the process that wrote this entry still exists."""
        if psutil is None:
            return True  # cannot verify → trust the entry
        try:
            return psutil.pid_exists(self.pid)
        except Exception:
            return True


def _atomic_write(path: Path, payload: Dict[str, object]) -> None:
    """Writes ``payload`` to ``path`` atomically (temp file + rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp.replace(path)


class CrossProcessResourceRegistry:
    """File-backed registry coordinating resident models across processes.

    Obtain one bound to the shared data folder:

        registry = CrossProcessResourceRegistry(Path("~/.lollms/data"))
        registry.publish(entry)
        entries = registry.read_all()          # prunes dead owners
        registry.request_unload("whisper")     # HTTP /unload (cross-process)
    """

    def __init__(self, data_folder: Path) -> None:
        self.data_folder = Path(data_folder).expanduser()
        self.registry_path = self.data_folder / _REGISTRY_FILENAME
        self.lock_path = self.data_folder / _LOCK_FILENAME
        self._thread_lock = threading.RLock()
        try:
            self.data_folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # ── Low-level I/O ────────────────────────────────────────────────────────
    def _load_raw(self) -> Dict[str, dict]:
        try:
            with open(self.registry_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                entries = data.get("entries", {})
                return entries if isinstance(entries, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        return {}

    def _write_raw(self, entries: Dict[str, dict]) -> None:
        try:
            _atomic_write(self.registry_path, {"entries": entries, "updated": time.time()})
        except OSError:
            pass

    def _store(self):
        """Returns the file lock (or a null context when filelock is absent)."""
        if FileLock is None:
            return _NullLock()
        try:
            return FileLock(str(self.lock_path), timeout=10)
        except Exception:  # pragma: no cover
            return _NullLock()

    # ── Public API ───────────────────────────────────────────────────────────
    def publish(self, entry: RegistryEntry, pid: Optional[int] = None) -> None:
        """Upserts ``entry`` under ``entry.name``.

        By default the entry is stamped with the CURRENT process id, so a worker
        always owns what it writes. Pass an explicit ``pid`` only to record a
        record on behalf of another process (e.g. a supervisor mirroring a
        child, or a test simulating a peer worker).
        """
        entry.pid = pid if pid is not None else os.getpid()
        with self._thread_lock:
            try:
                with self._store():
                    entries = self._load_raw()
                    entries[entry.name] = asdict(entry)
                    self._write_raw(entries)
            except Exception:
                pass

    def remove(self, name: str) -> None:
        """Removes ``name`` only when this process owns the entry."""
        with self._thread_lock:
            try:
                with self._store():
                    entries = self._load_raw()
                    existing = entries.get(name)
                    if existing and existing.get("pid") == os.getpid():
                        del entries[name]
                        self._write_raw(entries)
            except Exception:
                pass

    def touch(self, name: str) -> None:
        """Refreshes the ``last_used`` timestamp for ``name`` (current owner)."""
        with self._thread_lock:
            try:
                with self._store():
                    entries = self._load_raw()
                    existing = entries.get(name)
                    if existing and existing.get("pid") == os.getpid():
                        existing["last_used"] = time.time()
                        self._write_raw(entries)
            except Exception:
                pass

    def read_all(self, prune_dead: bool = True) -> List[RegistryEntry]:
        """Returns every live entry (pruning dead owners when asked)."""
        with self._thread_lock:
            entries = self._load_raw()

        result: List[RegistryEntry] = []
        pruned = False
        for name, raw in list(entries.items()):
            try:
                entry = RegistryEntry(**{**raw, "name": name})
            except TypeError:
                pruned = True
                entries.pop(name, None)
                continue
            if prune_dead and not entry.is_owner_alive():
                pruned = True
                entries.pop(name, None)
                continue
            result.append(entry)

        if pruned:
            with self._thread_lock:
                try:
                    with self._store():
                        self._write_raw(entries)
                except Exception:
                    pass
        return result

    def request_unload(self, name: str, timeout_s: float = 10.0) -> bool:
        """Asks the daemon identified by ``name`` to unload its model over HTTP.

        Cross-process eviction works because the shared daemons (whisper, bark,
        piper, xtts, diffusers) already expose an unload endpoint on loopback.
        Returns True only on an HTTP 200 response.
        """
        entry = next((e for e in self.read_all() if e.name == name), None)
        if entry is None or not entry.port:
            return False
        endpoint = entry.unload_endpoint or "/unload"
        url = f"http://127.0.0.1:{entry.port}{endpoint}"
        try:
            import requests  # local import: keep module import cheap
            resp = requests.post(url, timeout=timeout_s)
            return resp.status_code == 200
        except Exception:
            return False


class _NullLock:
    """No-op context manager used when ``filelock`` is unavailable."""

    def __enter__(self) -> "_NullLock":
        return self

    def __exit__(self, *exc_info) -> bool:
        return False
