
# Model Zoo — One-Click Local Model Installation

This guide explains the **unified local model installation** layer that makes
installing and using local models effortless for non-pro users, from **any**
lollms_client app — the CLI setup wizard, the `lollms-code` GUI, REST/admin
surfaces, or your own scripts.

- **One catalogue** (each binding's `zoo.yaml`) shown identically everywhere.
- **Hardware-aware**: entries are matched to your detected VRAM/RAM and
  pre-configured (context window, KV-cache precision, GPU offload) for your machine.
- **One click** installs runtime + weights + (vision) projector + profile.
- **Any app, same behaviour.**

---

## 1. The big picture

```
   CLI wizard  ─┐
   lollms-code ─┤   ┌──────────────────────────┐   ┌────────────────────┐
   REST / admin ─┼──▶│   LocalModelInstaller   │──▶│  binding zoo.yaml   │
   your script ─┘   │  list · plan · install    │   │ (llama_cpp, sdcpp…) │
                     │  recommend · events       │   └────────────────────┘
                     └────────────┬─────────────┘
                                  │
                  ┌───────────────▼────────────────┐
                  │ HardwareProfile (VRAM/RAM tier) │
                  └─────────────────────────────────┘
```

The installer reads each local binding's `zoo.yaml`, normalises it to a common
`ModelEntry`, adapts it to the host, and exposes:
`list(...)`, `plan(entry)`, `recommend(modality)`, `install(entry)` (an event
generator covering runtime + download + projector + profile).

---

## 2. Quick start

### 2.1 From Python (any app)

```python
from lollms_client import LocalModelInstaller

installer = LocalModelInstaller()          # auto-detects your hardware

# What can I install on THIS machine?  (only what fits)
for entry in installer.list(modality="llm", only_fitting=True):
    print(f"{entry.title}  ~{entry.size_gb:.1f} GB  fits={entry.fits}")

# Best pick for this machine
best = installer.recommend("llm")
print("Recommended:", best.title)

# What will installing it do?
plan = installer.plan(best)
for step, required in plan.steps:
    print(" -", step)

# Install, with a single uniform progress stream
events = installer.install(best)
for ev in events:
    print(ev["stage"], ev["percent"], ev["message"], ev.get("error"))
```

Event stages: `start`, `runtime`, `download`, `projector`, `profile`, `done`.

### 2.2 Install by name / id / index

```python
# By canonical id
installer.install(next(e for e in installer.list("llm") if e.id.endswith("gemma-4-12b-it-UD-Q4_K_XL.gguf")))

# Through the client (works even before a binding is mounted)
client.install_model("gemma-4-12b-it-UD-Q4_K_XL.gguf", modality="llm")
```

`LollmsClient.install_model(model_name, modality)` accepts a canonical id, a
filename, a family name, or a flat index, and falls back to the installer when
no binding instance is mounted — so "install model X" behaves identically across
LLM / image / audio modalities.

### 2.3 From the CLI setup wizard

```bash
lollms-config --simple
```

The simple wizard now lists the **live zoo** (not a hard-coded list), shows only
models that fit your hardware, marks the recommended one with ⭐, and — after
selection — runs runtime + download + projector + profile in a single progress
pass. Optional **Image (TTI)** generation is offered through the same installer.

For fine control, `lollms-config --expert` exposes every binding/profile knob.

### 2.4 From the lollms-code GUI

Open **Settings → Model Zoo**. You get:

- a modality toggle (LLM / Image),
- an *"Only models that fit my hardware"* switch,
- a hardware-fitted list with a **Recommended** badge and capability tags,
- a single **Install** button that streams progress and refreshes when done.

The GUI, CLI wizard and REST all call the same `LocalModelInstaller` — no
divergent catalogues.

---

## 3. Hardware awareness

`LocalModelInstaller` uses `HardwareProfile` (via `detect_hardware()`):

| Field | Meaning |
|---|---|
| `vram_gb` | Primary GPU VRAM (GiB) |
| `unified_memory` | Apple Silicon (VRAM = system RAM) |
| `system_ram_gb` | Total physical RAM |
| `effective_gpu_budget_gb` | Budget compared against model size |
| `tier_label()` | `cpu` / `8gb` / `16gb` / `24gb` / `32gb+` |

Each entry's `recommended_config` is **adapted** to the budget:

- context window is downscaled on smaller cards (e.g. 64K → 32K on 16 GB, → 8K on ≤8 GB),
- KV-cache precision drops to `q4_0` when weights + headroom exceed the budget,
- `--no-mmproj-offload` is added for vision models below ~18 GB,
- CPU-only hosts get `n_gpu_layers=0`,
- every entry is marked `fits` (✓/⚠).

You can adapt manually with the same pure function:

```python
from lollms_client.llm_bindings.llama_cpp_server import adapt_config_to_hardware
cfg = adapt_config_to_hardware(recommended, size_gb=7.4, has_mmproj=True)
```

---

## 4. Adding a binding to the zoo

1. Put a `zoo.yaml` next to the binding module (`<modality>_bindings/<binding>/zoo.yaml`).
2. Register the binding in `_ZOO_BINDINGS` in
   `lollms_client/lollms_model_installer.py`:

   ```python
   _ZOO_BINDINGS = {
       "llama_cpp_server": ("llm", "llama_cpp"),
       "sdcpp":            ("tti", "sd_cpp"),
       "my_binding":       ("tti", "my_runtime"),   # ← new
   }
   ```

Two shapes are understood automatically:
- **dict shape** (llama_cpp): `models: {id: {repo, variants:[{file, size_gb}], mmproj_files, recommended_config, min_vram_gb, …}}`
- **list shape** (sdcpp / audio): `models: [{name, repo, file, size ("~7 GB"), description, …}]`

3. (Optional) Make the binding expose the normalised API by inheriting the mixin:

   ```python
   from lollms_client.lollms_model_installer import ZooCapableMixin

   class MyBinding(LollmsTTIBinding, ZooCapableMixin):
       zoo_binding_name = "my_binding"
   ```

   The mixin adds `get_zoo_entries()`, `list_models_zoo()`, and a uniform
   `install_model(id | filename | index)` on top of the binding's `zoo.yaml`
   and `pull_model`. Existing `get_zoo` / `download_from_zoo` keep working.

---

## 5. The `ModelEntry` contract

```python
@dataclass
class ModelEntry:
    id: str                    # "llama_cpp_server:org/repo/file.gguf"
    modality: str              # llm | tti | tts | stt | ttv | ttm
    binding: str
    family: str                # "Gemma 4 12B"
    title: str                 # "Gemma 4 12B (UD-Q4_K_XL)"
    description: str
    size_gb: float | None
    min_vram_gb: float | None
    context_size: int | None
    params_b / active_params_b
    capabilities: list[str]    # vision, tools, reasoning, coding, moe
    artifacts: list[Artifact]  # weights (split-shard aware)
    projectors: list[Artifact] # mmproj / audio encoder
    recommended_config: dict   # launch + sampling
    runtime: str | None        # llama_cpp | sd_cpp
    fits: bool | None          # set at list-time
    resolved_config: dict      # hardware-adapted launch config
```

`entry.to_dict()` is JSON-friendly for REST / GUI rendering.

---

## 6. Backward compatibility

- Bindings keep `get_zoo()`, `download_from_zoo(index)`, `install_model(...)`.
- `get_simple_setup_plan()` returns the **same shape** as before
  (`{hardware, models, recommended_id}`); its `models` now come from the live
  zoo when available, falling back to the built-in curated list.
- Exports added to `lollms_client`: `LocalModelInstaller`, `ModelEntry`,
  `ZooCapableMixin`.

---

## 7. Examples

### 7.1 A minimal "install the best LLM for this box"

```python
from lollms_client import LocalModelInstaller

inst = LocalModelInstaller()
entry = inst.recommend("llm")
if entry is None:
    raise SystemExit("No model fits this machine.")
print(f"Installing {entry.title} (~{entry.size_gb:.1f} GB)…")
for ev in inst.install(entry):
    if ev.get("error"):
        print("ERROR:", ev["message"]); break
    print(f"[{ev['percent']:3d}%] {ev['stage']:9s} {ev['message']}")
```

### 7.2 REST/admin streaming install

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from lollms_client import LocalModelInstaller
import json

app = FastAPI()

@app.get("/zoo/{modality}")
def zoo(modality: str, only_fitting: bool = True):
    inst = LocalModelInstaller()
    return [e.to_dict() for e in inst.list(modality=modality, only_fitting=only_fitting)]

@app.post("/zoo/{entry_id}/install")
def install(entry_id: str):
    inst = LocalModelInstaller()
    entry = next((e for e in inst.list() if e.id == entry_id), None)
    if entry is None:
        return {"status": False, "message": "not found"}

    def stream():
        for ev in inst.install(entry):
            yield json.dumps(ev) + "\n"
    return StreamingResponse(stream(), media_type="application/x-ndjson")
```

### 7.3 Register the installed model into an env config map (wizard-style)

```python
from lollms_client import LocalModelInstaller

config_map = {}
inst = LocalModelInstaller()
entry = inst.recommend("llm")
for ev in inst.install(entry, config_map=config_map):
    print(ev["stage"], ev["message"])

# config_map now holds LLM_BINDINGS_MASTER_* + LLM_PROFILES_MASTER_*
# with the hardware-resolved CTX_SIZE / N_GPU_LAYERS / VISION_ENABLED.
```

### 7.4 Image models (TTI) through the same API

```python
from lollms_client import LocalModelInstaller

inst = LocalModelInstaller()
img = inst.recommend("tti")
print("Image model:", img.title, f"~{img.size_gb:.1f} GB")
for ev in inst.install(img):
    print(ev["stage"], ev["percent"], ev["message"])
```
