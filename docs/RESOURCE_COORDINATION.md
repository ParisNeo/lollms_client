
# Local Model Resource Coordination

> **Applies to**: `lollms_client` core (`src/lollms_client/lollms_resource_manager.py`)
> and every binding that inherits `LollmsBaseBinding`.

Lollms-Client ships many bindings that load heavyweight models into local
memory (VRAM or RAM): LLM servers, STT (`whisper`), TTS (`bark`, `piper_tts`,
`xtts`, `vibevoice`, `FishSpeech`), TTI (`diffusers`, `gguf_diffusion`), and
more. Without a coordinator each binding independently grabs GPU memory, so a
second modality fails to allocate even though the first is idle — and nothing
ever asks an idle model to step aside.

The **resource coordination layer** solves this with a small, dependency-free,
process-wide singleton: `ResourceManager`.

---

## Table of Contents

1. [Design Principles](#1-design-principles)
2. [Priority Tiers](#2-priority-tiers)
3. [The Resource Contract](#3-the-resource-contract)
4. [The `ResourceManager` API](#4-the-resourcemanager-api)
5. [Coordination Semantics (Verified Behaviours)](#5-coordination-semantics-verified-behaviours)
6. [How Bindings Adopt the Contract](#6-how-bindings-adopt-the-contract)
7. [Modality Reference Table](#7-modality-reference-table)
8. [Telemetry & Diagnostics](#8-telemetry--diagnostics)
9. [Test Coverage](#9-test-coverage)
10. [Adding Coordination to a New Binding](#10-adding-coordination-to-a-new-binding)

---

## 1. Design Principles

The manager is deliberately minimal. It follows four hard invariants:

| Principle | Meaning |
|-----------|---------|
| **Release-only** | The manager **never loads** anything. Loading stays lazy and owned by each binding; the manager only *asks idle holders to release*. |
| **Opt-in & safe** | A binding that does not register is simply invisible. The manager degrades to a no-op, so existing code keeps working unchanged. |
| **Best-effort** | Every telemetry probe and release call is wrapped defensively. A raising holder can never crash a transcription/generation call. |
| **Priority-respecting** | The LLM (the most frequently used modality) is never auto-released to make room for a lower-tier modality. |

```python
# The manager is a process-wide singleton.
from lollms_client.lollms_resource_manager import get_resource_manager

mgr = get_resource_manager()      # == ResourceManager.instance()
```

---

## 2. Priority Tiers

Holders self-report a **keep-priority**. Higher value = more valuable to keep
resident.

| Constant | Value | Reserved for |
|----------|-------|--------------|
| `PRIORITY_CRITICAL` | `100` | LLM / chat model (protected) |
| `PRIORITY_NORMAL` | `50` | STT / TTS / TTI / TTV modalities |
| `PRIORITY_LOW` | `10` | One-shot / auxiliary work |

The **LLM is protected**: an STT or TTS binding that needs room can never evict
a resident LLM. An LLM binding, however, *can* evict idle lower-tier modality
holders (STT/TTS/TTI).

---

## 3. The Resource Contract

Every participating binding implements three methods. The contract lives in
`LocalResourceHolder` (a `@runtime_checkable` `Protocol`) so any object with
these methods participates — no inheritance required.

| Method | Returns | Purpose |
|--------|---------|---------|
| `resource_priority() -> int` | A `PRIORITY_*` value | Keep-value used to decide release order. |
| `resource_footprint() -> ResourceFootprint` | `device`, `estimated_bytes`, `loaded` | Coarse telemetry; used to decide *whether* a holder is reclaimable. |
| `release_resources() -> bool` | `True` if something was freed | Frees the resident model(s). |

```python
from lollms_client.lollms_resource_manager import ResourceFootprint

@dataclass
class ResourceFootprint:
    device: str = "unknown"        # "cuda", "cpu", "mps", ...
    estimated_bytes: int = 0       # self-estimated resident size
    loaded: bool = False           # is a model currently resident?
```

> **Note**: All values are *best-effort self-reports*. They are used only to
> pick release order and render diagnostics — never for correctness.

---

## 4. The `ResourceManager` API

| Method | Description |
|--------|-------------|
| `ResourceManager.instance()` | Returns the process-wide singleton (thread-safe, double-checked). |
| `register(name, holder)` | Registers (or replaces) a holder under a stable `name`. |
| `unregister(name)` | Removes a registration (no-op if absent). |
| `mark_used(name)` | Refreshes a holder's idle timer (call after every real use). |
| `ensure_capacity(requesting_name, needed_bytes=0, *, idle_grace_s=0.0, allow_llm_release=False)` | Releases idle lower/equal-priority holders so the caller can load. |
| `snapshot()` | Returns a diagnostic `list[dict]` of every holder's footprint. |
| `gpu_memory()` | Returns `{"free", "total", "used"}` bytes, or `None` when CUDA/torch is unavailable. |

### `ensure_capacity` parameters

- **`requesting_name`** — the caller's registration name. The caller itself is
  **never** released (a binding cannot evict itself).
- **`needed_bytes`** — estimated memory the caller needs. `0` means "unknown";
  the manager then releases at least one loaded lower-priority holder if any
  exists.
- **`idle_grace_s`** — a holder is only reclaimed if it has been idle at least
  this many seconds. Use a large value to protect just-used holders.
- **`allow_llm_release`** — when `True`, the `CRITICAL` tier becomes eligible
  for release too (still ordered last).

---

## 5. Coordination Semantics (Verified Behaviours)

The following behaviours are pinned by `test/test_resource_manager.py`:

1. **The requester is never released.** `ensure_capacity("X")` skips `X`.
2. **The critical LLM is protected** from a `NORMAL`-tier requester.
3. **The LLM can evict idle lower-tier holders** (STT/TTS/TTI).
4. **Unloaded holders are skipped** — only `loaded == True` holders are reclaimed.
5. **Release order is ascending priority** — `LOW` holders go before `NORMAL`;
   ties break least-recently-used first.
6. **Idle grace is respected** — a holder used within `idle_grace_s` is kept.
7. **`allow_llm_release` opts the critical tier in** — still ordered last.
8. **An unknown requester is safe** — passing a name that was never registered
   neither raises nor blocks reclamation.
9. **A failed release does not count as freed** — if `release_resources()`
   returns `False`, the holder is still considered loaded.

```
Request order example (LLM requester)
──────────────────────────────────────
low_holder ──▶ released first
normal_holder ──▶ released second
requester (LLM) ──▶ protected, never released
```

---

## 6. How Bindings Adopt the Contract

The contract is implemented **once** in `LollmsBaseBinding`
(`src/lollms_client/lollms_base_binding.py`), so **every binding inherits it**
via `super().__init__(...)`. There is no per-binding boilerplate required for
basic participation.

`LollmsBaseBinding` provides:

| Member | Default behaviour |
|--------|-------------------|
| Auto-registration in `__init__` | Keyed by `binding_name`; wrapped in `try/except` so it never blocks init. |
| `resource_priority()` | `CRITICAL` when the binding lives under `llm_bindings`, else `NORMAL`. **Remote bindings → `NORMAL`** (they hold no local memory). |
| `resource_footprint()` | Derived generically from `is_model_loaded()` / `ps()`. |
| `release_resources()` | Delegates to `unload_model()`; returns `False` when idle. |
| `request_capacity(needed_bytes=0)` | Calls the manager's `ensure_capacity(self.binding_name, ...)`. |
| `mark_resource_used()` | Calls the manager's `mark_used(self.binding_name)`. |

The seven **local** modality bindings override `resource_priority()` to return
`PRIORITY_NORMAL` and provide custom `resource_footprint()` /
`release_resources()` where a warm daemon can be unloaded more cheaply than a
full shutdown (see `whisper`'s `/unload` endpoint).

---

## 7. Modality Reference Table

| Modality | Binding | Priority | Release strategy |
|----------|---------|----------|------------------|
| STT | `WhisperSTTBinding` | `NORMAL` | `POST /unload` on the shared daemon (keeps HTTP layer + torch warm). |
| TTS | `BarkClientBinding` | `NORMAL` | `POST /unload_model` (falls back to `shutdown`). |
| TTS | `PiperClientBinding` | `NORMAL` | `shutdown` (lightweight daemon). |
| TTS | `XTTSClientBinding` | `NORMAL` | `shutdown`. |
| TTS | `VibeVoiceBinding` | `NORMAL` | Terminates the server subprocess. |
| TTS | `FishSpeechClientBinding` | `NORMAL` | Terminates the server subprocess. |
| TTI | `DiffusersTTIBinding` | `NORMAL` | `POST /unload_model` on the shared daemon. |
| TTI | `GGUFDiffusion` | `NORMAL` | Terminates the inference subprocess. |

All module bindings were verified to expose the full eight-method contract
(`is_local`, `is_model_loaded`, `has_active_resources`, `get_loaded_models`,
`unload_model`, `resource_priority`, `resource_footprint`, `release_resources`).

---

## 8. Telemetry & Diagnostics

`snapshot()` returns a per-holder report suitable for logging or a GUI status
panel:

```python
mgr = get_resource_manager()
for entry in mgr.snapshot():
    print(entry)
# {'name': 'whisper', 'priority': 50, 'device': 'cuda',
#  'estimated_bytes': 0, 'loaded': True}
```

`gpu_memory()` reports process-wide CUDA telemetry when torch is available:

```python
stats = get_resource_manager().gpu_memory()
# {'free': 8_000_000_000, 'total': 24_000_000_000, 'used': 16_000_000_000}
# or None when CUDA/torch is unavailable
```

A holder that raises inside its telemetry methods does **not** break the
snapshot: the manager falls back to a default footprint and `PRIORITY_LOW`.

---

## 9. Test Coverage

`test/test_resource_manager.py` pins the entire layer without loading any heavy
dependency (no torch, no model, no daemon):

- **`ResourceManager` semantics** — singleton, registration, snapshot telemetry,
  priority ordering, LLM protection, idle grace, failed-release handling.
- **`LollmsBaseBinding` contract** — auto-registration, priority derivation from
  `binding_dir`, remote-binding leniency, `release_resources` → `unload_model`
  delegation, best-effort `request_capacity` / `mark_resource_used`.
- **Modality binding contract presence** — parametrized structural checks that
  each binding class exposes the eight-method contract, plus a check that no
  modality override reports `CRITICAL`.

```bash
python -m pytest test/test_resource_manager.py -q
```

---

## 10. Adding Coordination to a New Binding

If your binding subclasses `LollmsBaseBinding`, you **already** participate —
no code required. Autoregistration assigns you a name equal to your
`binding_name`, and your priority derives from your `binding_dir`.

To customise the behaviour, override any of:

```python
class MyBinding(LollmsBaseBinding):
    def is_local(self) -> bool:
        return True                          # enable resource accounting

    def resource_priority(self) -> int:
        return PRIORITY_NORMAL               # STT/TTS/TTI tier

    def resource_footprint(self) -> ResourceFootprint:
        return ResourceFootprint(device="cuda", estimated_bytes=0, loaded=self._loaded)

    def release_resources(self) -> bool:
        # Prefer a warm unload over a full shutdown when your daemon supports it.
        return self.unload_model()
```

Only override `release_resources()` when a **cheaper** unload path exists than
the generic `unload_model()` delegation. The base implementation is already
correct for most bindings.

---

## See Also

- [`UNIVERSAL_MODEL_PROFILES.md`](UNIVERSAL_MODEL_PROFILES.md) — the two-tier
  profile architecture that constructs every binding.
- [`STT_BINDINGS.md`](STT_BINDINGS.md) — the STT base contract, including the
  Whisper daemon's `/unload` endpoint used by `release_resources()`.
