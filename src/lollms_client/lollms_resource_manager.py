
"""Central, opt-in resource coordination for locally-loaded models.

lollms_client ships many bindings that load heavyweight models into local
memory (VRAM or RAM): LLM servers, STT, TTS, TTI and video bindings. Without a
coordinator each binding independently grabs GPU memory, so a second modality
fails to allocate even though the first is idle — and nothing ever asks an idle
model to step aside.

This module provides a small, dependency-free :class:`ResourceManager` that:

* **Tracks** every binding that holds local resources via a light contract
  (:class:`LocalResourceHolder`).
* **Frees** memory on demand (:meth:`ResourceManager.ensure_capacity`) by
  releasing the *least valuable* holders first.
* **Respects priority** — the LLM (``critical``) is never auto-released to make
  room for a lower-tier modality; only idle lower/equal-tier holders are
  reclaimed, and never the requesting holder itself.
* **Reports** coarse footprint telemetry (per-holder estimate + process-wide GPU
  free/total when ``torch`` is importable).

Design constraints
------------------
* **Never loads anything.** The manager only *releases*. Loading stays lazy and
  owned by each binding.
* **Opt-in and safe.** A binding that does not register is simply invisible; the
  manager degrades to a no-op so existing code keeps working unchanged.
* **Best-effort.** All telemetry is wrapped defensively; a probe failure never
  raises into a transcription/generation call.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, runtime_checkable

# Priority tiers. Higher value = more valuable to keep resident.
# The LLM is the most frequently used modality, so it is protected.
PRIORITY_CRITICAL = 100   # LLM / chat model
PRIORITY_NORMAL = 50      # STT / TTS / TTI / TTV
PRIORITY_LOW = 10         # one-shot / auxiliary

# An idle holder may only be reclaimed automatically if it has not been used for
# at least this many seconds, unless the caller explicitly overrides.
DEFAULT_IDLE_GRACE_S = 0.0


@dataclass
class ResourceFootprint:
    """A holder's estimated runtime footprint.

    All values are best-effort self-reports, used only to decide release order
    and to render diagnostics — never for correctness.
    """

    device: str = "unknown"          # "cuda", "cpu", "mps", ...
    estimated_bytes: int = 0          # self-estimated resident size
    loaded: bool = False              # whether a model is currently resident


@runtime_checkable
class LocalResourceHolder(Protocol):
    """Minimal contract a binding implements to participate in coordination.

    Every method is optional in practice: the manager calls them defensively and
    tolerates a raising/partial implementation.
    """

    def resource_priority(self) -> int:
        """Returns this holder's keep-priority (see ``PRIORITY_*``)."""
        ...

    def resource_footprint(self) -> ResourceFootprint:
        """Returns the holder's current :class:`ResourceFootprint`."""
        ...

    def release_resources(self) -> bool:
        """Frees the holder's model memory. Returns True if it released anything."""
        ...


@dataclass
class _Registration:
    name: str
    holder: LocalResourceHolder
    last_used: float = field(default_factory=time.time)


class ResourceManager:
    """Process-wide coordinator for locally-loaded model resources.

    Obtain the singleton via :meth:`instance`. Registration is explicit:

        ResourceManager.instance().register("whisper", self)

    The manager never creates or loads models; it only asks registered holders
    to release memory when another holder needs room.
    """

    _instance: Optional["ResourceManager"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._registrations: Dict[str, _Registration] = {}
        # Lazily bound file-backed registry (cross-process coordination). Set via
        # ``bind_shared_folder`` so a binding/app can point every worker at the
        # same shared data folder.
        self._registry = None  # type: ignore[assignment]

    # ── Cross-process registry ───────────────────────────────────────────────
    def bind_shared_folder(self, data_folder: Path) -> None:
        """Binds a cross-process registry rooted at ``data_folder``.

        All worker processes that resolve the SAME ``data_folder`` can then see
        and reclaim each other's resident models. Safe to call repeatedly.
        """
        try:
            from lollms_client.lollms_resource_registry import (
                CrossProcessResourceRegistry,
            )
            self._registry = CrossProcessResourceRegistry(Path(data_folder))
        except Exception:
            self._registry = None

    def _ensure_registry(self):
        """Returns the registry, lazily binding it to the default data folder."""
        if self._registry is not None:
            return self._registry
        try:
            from lollms_client.lollms_paths import get_data_folder
            from lollms_client.lollms_resource_registry import (
                CrossProcessResourceRegistry,
            )
            self._registry = CrossProcessResourceRegistry(Path(get_data_folder(None)))
        except Exception:
            self._registry = None
        return self._registry

    def _publish_entry(self, name: str, holder: LocalResourceHolder) -> None:
        """Publishes ``name``'s footprint to the shared registry (best-effort)."""
        registry = self._ensure_registry()
        if registry is None:
            return
        try:
            from lollms_client.lollms_resource_registry import RegistryEntry
            fp = self._safe_footprint(name)
            priority = self._safe_priority(name)
            port = None
            unload_endpoint = None
            try:
                port = holder.resource_port()  # optional richer contract
            except Exception:
                port = None
            try:
                unload_endpoint = holder.resource_unload_endpoint()
            except Exception:
                unload_endpoint = None
            gpu = self.gpu_memory() or {}
            registry.publish(RegistryEntry(
                name=name,
                pid=os.getpid(),
                priority=priority,
                port=port,
                device=fp.device,
                estimated_bytes=fp.estimated_bytes,
                loaded=fp.loaded,
                unload_endpoint=unload_endpoint,
                gpu_free=gpu.get("free"),
                gpu_total=gpu.get("total"),
            ))
        except Exception:
            pass

    # ── Singleton ────────────────────────────────────────────────────────────
    @classmethod
    def instance(cls) -> "ResourceManager":
        """Returns the process-wide :class:`ResourceManager` singleton."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── Registration ─────────────────────────────────────────────────────────
    def register(self, name: str, holder: LocalResourceHolder) -> None:
        """Registers (or replaces) a holder under a stable ``name``."""
        with self._lock:
            self._registrations[name] = _Registration(name=name, holder=holder)
        self._publish_entry(name, holder)

    def unregister(self, name: str) -> None:
        """Removes a holder registration (no-op if absent)."""
        with self._lock:
            self._registrations.pop(name, None)

    def mark_used(self, name: str) -> None:
        """Records that ``name`` was just used (refreshes its idle timer)."""
        with self._lock:
            reg = self._registrations.get(name)
            if reg is not None:
                reg.last_used = time.time()
        registry = self._ensure_registry()
        if registry is not None:
            try:
                registry.touch(name)
                reg = self._registrations.get(name)
                if reg is not None:
                    self._publish_entry(name, reg.holder)
            except Exception:
                pass

    # ── Telemetry ────────────────────────────────────────────────────────────
    @staticmethod
    def gpu_memory() -> Optional[Dict[str, int]]:
        """Returns ``{"free", "total", "used"}`` bytes for the default CUDA
        device, or ``None`` when CUDA/torch is unavailable."""
        try:
            import torch  # noqa: PLC0415 - optional dependency, probed lazily
            if not torch.cuda.is_available():
                return None
            free, total = torch.cuda.mem_get_info()
            return {"free": int(free), "total": int(total), "used": int(total - free)}
        except Exception:
            return None

    def snapshot(self) -> List[Dict[str, object]]:
        """Returns a diagnostic list of every registered holder's footprint."""
        with self._lock:
            names = list(self._registrations.keys())
        report: List[Dict[str, object]] = []
        for name in names:
            try:
                fp = self._safe_footprint(name)
                priority = self._safe_priority(name)
            except Exception:
                continue
            report.append({
                "name": name,
                "priority": priority,
                "device": fp.device,
                "estimated_bytes": fp.estimated_bytes,
                "loaded": fp.loaded,
            })
        return report

    # ── Defensive contract accessors ─────────────────────────────────────────
    def _safe_priority(self, name: str) -> int:
        with self._lock:
            reg = self._registrations.get(name)
        if reg is None:
            return PRIORITY_LOW
        try:
            return int(reg.holder.resource_priority())
        except Exception:
            return PRIORITY_LOW

    def _safe_footprint(self, name: str) -> ResourceFootprint:
        with self._lock:
            reg = self._registrations.get(name)
        if reg is None:
            return ResourceFootprint()
        try:
            fp = reg.holder.resource_footprint()
            return fp if isinstance(fp, ResourceFootprint) else ResourceFootprint()
        except Exception:
            return ResourceFootprint()

    def _invoke_release(self, name: str) -> bool:
        with self._lock:
            reg = self._registrations.get(name)
        if reg is None:
            return False
        try:
            return bool(reg.holder.release_resources())
        except Exception:
            return False

    # ── Capacity coordination ────────────────────────────────────────────────
    def ensure_capacity(
        self,
        requesting_name: str,
        needed_bytes: int = 0,
        *,
        idle_grace_s: float = DEFAULT_IDLE_GRACE_S,
        allow_llm_release: bool = False,
    ) -> bool:
        """Frees memory from idle holders so ``requesting_name`` can load a model.

        Release order is **ascending priority** (low-value modalities first),
        skipping the requester itself and — unless ``allow_llm_release`` is set —
        any ``critical`` (LLM) holder. A holder is only released when it is
        currently loaded AND (its idle time >= ``idle_grace_s``). The caller's
        idle timer is refreshed afterwards.

        Args:
            requesting_name: Registration name of the caller needing room.
            needed_bytes: Estimated memory the caller needs (0 = unknown; then at
                least one lower-priority holder is released if any is loaded).
            idle_grace_s: Minimum idle seconds before a holder may be reclaimed.
            allow_llm_release: When True, critical holders become eligible too
                (still lowest in the ordering tie-break: highest priority last).

        Returns:
            True if, after reclaiming, the request may proceed (always True when
            no lower-value loaded holder remained — the caller decides to attempt
            the load regardless).
        """
        now = time.time()
        with self._lock:
            names = list(self._registrations.keys())

        candidates: List[tuple[int, float, str]] = []
        for name in names:
            if name == requesting_name:
                continue
            priority = self._safe_priority(name)
            if priority >= PRIORITY_CRITICAL and not allow_llm_release:
                continue
            fp = self._safe_footprint(name)
            if not fp.loaded:
                continue
            with self._lock:
                reg = self._registrations.get(name)
                last_used = reg.last_used if reg else now
            if now - last_used < idle_grace_s:
                continue
            candidates.append((priority, last_used, name))

        # Lower priority first; among equal priority, least-recently-used first.
        candidates.sort(key=lambda item: (item[0], item[1]))

        released_any = False
        for _priority, _last_used, name in candidates:
            if self._invoke_release(name):
                released_any = True
                self._publish_after_release(name)

        self.mark_used(requesting_name)

        # Second stage: reclaim across PROCESS boundaries. Only idle, loaded,
        # lower/equal-priority peers owned by OTHER processes are evicted, via
        # their daemon's HTTP unload endpoint. The critical LLM stays protected
        # unless explicitly allowed.
        released_cross = self._reclaim_cross_process(
            requesting_name,
            idle_grace_s=idle_grace_s,
            allow_llm_release=allow_llm_release,
        )

        return released_any or released_cross or needed_bytes == 0

    def _publish_after_release(self, name: str) -> None:
        """Refreshes a holder's registry record after it voluntarily released."""
        with self._lock:
            reg = self._registrations.get(name)
        if reg is not None:
            try:
                self._publish_entry(name, reg.holder)
            except Exception:
                pass

    def _reclaim_cross_process(
        self,
        requesting_name: str,
        *,
        idle_grace_s: float,
        allow_llm_release: bool,
    ) -> bool:
        """Evicts idle resident models owned by OTHER worker processes.

        Uses the shared file-backed registry to discover peers and their daemon
        ports, then triggers each daemon's HTTP unload endpoint. This is what
        lets, e.g., a Whisper worker make room by evicting an idle Bark daemon
        that lives in a different FastAPI worker process.
        """
        registry = self._ensure_registry()
        if registry is None:
            return False
        try:
            entries = registry.read_all()
        except Exception:
            return False

        now = time.time()
        candidates = []
        for entry in entries:
            if entry.pid == os.getpid():
                continue  # same process → already handled by the in-proc stage
            if entry.name == requesting_name:
                continue
            if entry.priority >= PRIORITY_CRITICAL and not allow_llm_release:
                continue
            if not entry.loaded:
                continue
            if now - entry.last_used < idle_grace_s:
                continue
            candidates.append(entry)

        candidates.sort(key=lambda e: (e.priority, e.last_used))

        released_any = False
        for entry in candidates:
            try:
                if registry.request_unload(entry.name):
                    released_any = True
            except Exception:
                continue
        return released_any


# Convenience façade so bindings do not need to import the class directly.
def get_resource_manager() -> ResourceManager:
    """Returns the process-wide :class:`ResourceManager` singleton."""
    return ResourceManager.instance()
