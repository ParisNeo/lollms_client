
# Custom Model Configuration from a Binding's `description.yaml`

This guide explains how to **discover the configurable fields a binding exposes**, then use them to **configure a specific model pulled from the binding's model zoo**.

Two files describe everything you need:

| File | Purpose |
|------|---------|
| `llm_bindings/<binding>/description.yaml` | Declares the configurable fields (`global_input_parameters`, `model_input_parameters`) plus `commands` (e.g. `pull_model`) and their `templates`. |
| `llm_bindings/<binding>/zoo.yaml` | Curated catalog of downloadable models (repo ids, GGUF variants, size, mmproj files). |

Both are plain YAML and are exposed to Python through public APIs, so you never have to hard-code a binding's field names.

---

## 1. Discover the binding's fields

Every binding ships a `description.yaml`. Its parameters are split into two tiers:

- **`global_input_parameters`** — one-time, instance-level settings (server host/port, paths, capacity limits). Passed once when creating the binding.
- **`model_input_parameters`** — the **single canonical** declaration of everything the app sends to *define a profile*: the model identity (`model_name`) **and** the per-model launch knobs that legitimately differ from one model to the next (`ctx_size`, `n_gpu_layers`, `n_parallel`, `flash_attn`, …). These are the fields you populate per model when configuring from the zoo.

> **Legacy fallback:** older bindings may still split their per-model knobs into a separate `model_profiles_input_parameters` block. The configuration engine (`get_model_profile_schema` / `_get_model_profile_schema`) **merges** both blocks, deduplicating by parameter name, so either declaration is honoured. New bindings should declare every per-model knob under `model_input_parameters` only.

Load the raw description via the manager:

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()

# Full list of bindings, each dict is the parsed description.yaml (+ 'binding_name')
bindings = manager.get_available_bindings()

llama_desc = next(b for b in bindings if b["binding_name"] == "llama_cpp_server")

global_fields   = llama_desc.get("global_input_parameters", [])

# Per-profile fields: model identity + per-model launch knobs, declared under
# `model_input_parameters` (the engine also merges a legacy
# `model_profiles_input_parameters` block when present).
profile_fields  = llama_desc.get("model_input_parameters", [])

for f in profile_fields:
    print(f["name"], f["type"], f.get("default"))
```

Each field entry is a dict with at least `name`, `type`, `description`, and usually `default` / `mandatory`. Use it as the **authoritative schema** — never guess parameter names.

### Build a config dict from the declared schema

Rather than hand-listing keys, iterate the declared fields so your config survives binding upgrades:

```python
def build_config(field_specs, overrides):
    """Return a dict containing every declared field, honoring overrides."""
    config = {}
    for spec in field_specs:
        name = spec["name"]
        config[name] = overrides.get(name, spec.get("default"))
    return config
```

`build_config(profile_fields, {"ctx_size": 8192, "n_gpu_layers": -1})` yields a dict with **all** declared profile keys, your explicit values winning over defaults.

---

## 2. Pick a model from the zoo

`zoo.yaml` catalogs models known to work with the binding. Read it via the binding's `get_zoo()` (it is loaded lazily and normalized into a dict of model entries):

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()
# Minimal instance only to reach the zoo catalog
probe = manager.create_binding("llama_cpp_server", models_path="data/models/llama_cpp_models")
zoo = probe.get_zoo()

# pick a model entry
entry = zoo["models"]["unsloth/Inkling-2-Mini-GGUF"]
print(entry["repo"])            # Hugging Face repo id
print(entry["context_size"])    # max supported tokens
print(entry["variants"][0])     # {'file': ..., 'quant': ..., 'size_gb': ...}
print(entry["mmproj_files"])    # optional vision projectors
```

A zoo entry tells you **which repo + file to download**, and its `context_size` gives a sensible starting `ctx_size` for the profile you are about to build.

---

## 3. Assemble the model configuration

A model configuration combines:

1. **The zoo entry** — `repo`, `variants[i].file`, optional `mmproj_files`.
2. **The profile fields** — every `model_input_parameters` key, seeded with defaults and overridden by your choices.

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()
desc = next(b for b in manager.get_available_bindings() if b["binding_name"] == "llama_cpp_server")
profile_fields = desc["model_input_parameters"]

# ---- choose a zoo model + quant ----
probe = manager.create_binding("llama_cpp_server", models_path="data/models/llama_cpp_models")
zoo = probe.get_zoo()
model_id = "unsloth/Inkling-2-Mini-GGUF"
entry = zoo["models"][model_id]
variant = entry["variants"][0]                     # or pick by entry['variants'][i]['quant']

# ---- derive overrides from the zoo entry ----
overrides = {
    "ctx_size": entry.get("ctx_size", 16000),   # start from the model's max, then trim
    "n_gpu_layers": -1,                            # offload all layers to GPU
    "n_parallel": 1,
    "flash_attn": True,
    # multimodal: bool(entry.get("mmproj_files")),
}

# ---- merge declared defaults + overrides ----
model_profile_config = {}
for spec in profile_fields:
    name = spec["name"]
    model_profile_config[name] = overrides.get(name, spec.get("default"))

# the selected GGUF file drives model_name (also a model_input_parameters key)
model_profile_config["model_name"] = variant["file"]
```

At this point `model_profile_config` is a complete, schema-validated dict for one model.

---

## 4. Create the binding with the custom model config

`create_binding(binding_name, **kwargs)` forwards every keyword argument straight into the binding constructor. For `llama_cpp_server`, profile knobs are read verbatim from `kwargs`, while `binding_config` carries the instance-level (global) settings:

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()
client = manager.create_binding(
    "llama_cpp_server",
    binding_config={
        "host": "localhost",
        "port": 0,                          # auto-assign
        "models_path": "data/models/llama_cpp_models",
        "binaries_path": "data/bin/llama_cpp_bin",
        "max_active_models": 1,
        "idle_timeout": -1,
    },
    # ...model_profile_config spread as individual kwargs
    **{
        "model_name": model_profile_config["model_name"],
        "ctx_size": model_profile_config["ctx_size"],
        "n_gpu_layers": model_profile_config["n_gpu_layers"],
        "n_parallel": model_profile_config["n_parallel"],
        "flash_attn": model_profile_config["flash_attn"],
        # include any other profile keys you set above
    },
)

print(client.is_model_loaded(client.model_name))
```

> **Note on merge semantics.** `binding_config` values are read as-is from `kwargs` by the binding's `__init__`. Profile keys (`ctx_size`, `n_gpu_layers`, …) live at the *same* `kwargs` level for `llama_cpp_server` because the client forwards them unchanged; other bindings may consume them exclusively from `binding_config`. When in doubt, follow the binding's own `__init__` (its `description.yaml` tiers tell you where each field belongs).

---

## 5. Download the model first (optional)

If the model is not yet on disk, pull it before creating the binding. `commands` in `description.yaml` declare `pull_model`'s parameters; `templates` provide ready-made `repo_id`/`filename`/`mmproj_filename` combos:

```python
status, message = probe.pull_model(
    repo_id=entry["repo"],
    filename=variant["file"],
    # For vision models, also pass a projector from entry["mmproj_files"]:
    # mmproj_filename=entry["mmproj_files"][0]["file"] if entry.get("mmproj_files") else None,
)
assert status, message
```

You can enumerate the curated `templates` from the description to offer one-click presets:

```python
pull_cmd = next(c for c in desc["commands"] if c["name"] == "pull_model")
for tpl in pull_cmd.get("templates", []):
    print(tpl["name"], "->", tpl["parameters"])
```

Each template's `parameters` are exactly the `pull_model` kwargs to pass.

---

## 6. Putting it all together

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()
desc    = next(b for b in manager.get_available_bindings()
               if b["binding_name"] == "llama_cpp_server")

global_fields  = desc["global_input_parameters"]
profile_fields = desc["model_input_parameters"]

# instance-level config, defaults from the global tier
binding_config = {f["name"]: f.get("default") for f in global_fields}
binding_config["models_path"] = "data/models/llama_cpp_models"

# peek the zoo through a light instance
probe = manager.create_binding("llama_cpp_server", **binding_config)
entry = probe.get_zoo()["models"]["unsloth/Inkling-2-Mini-GGUF"]
variant = entry["variants"][0]

# per-model config from declared profile fields
overrides = {"ctx_size": entry.get("context_size", 4096), "n_gpu_layers": -1}
model_cfg = {f["name"]: overrides.get(f["name"], f.get("default")) for f in profile_fields}
model_cfg["model_name"] = variant["file"]

# download then instantiate the model with its custom configuration
probe.pull_model(repo_id=entry["repo"], filename=variant["file"])
client = manager.create_binding("llama_cpp_server", binding_config=binding_config, **model_cfg)
```

Because every key comes from the binding's own `description.yaml`, this pattern works **unchanged** for any binding: swap `"llama_cpp_server"` for another name and read its declared fields and its `zoo.yaml` instead.

---

## Quick reference

| Need | Where |
|------|-------|
| Configurable fields for a binding | `description.yaml` → `global_input_parameters`, `model_input_parameters` (per-profile: model identity + launch knobs; legacy `model_profiles_input_parameters` is still merged) |
| Downloadable models, quants, sizes, mmproj | `zoo.yaml` → `models.<repo>.{repo, variants, mmproj_files, context_size}` |
| Programmatic description access | `LollmsLLMBindingManager().get_available_bindings()` |
| Programmatic zoo access | `binding.get_zoo()` |
| Pull a model | `binding.pull_model(repo_id=..., filename=...)` |
| Instantiate with custom config | `manager.create_binding(binding_name, binding_config={...}, **profile_kwargs)` |
