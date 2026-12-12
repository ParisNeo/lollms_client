---
name: Lollms Model Installation and Local Servers
description: Install GGUF models from Hugging Face or the zoo, handle quant subfolders and split shards, bind vision projectors, and launch local servers.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, models, gguf, llamacpp, zoo, mmproj, vision, servers, profiles]
visibility: loadable
modifiable: true
---

# Lollms Model Installation and Local Servers

**When to use this skill**
- You must download and run a GGUF model locally.
- A Hugging Face repo has quant subfolders or split shards and the download fails.
- You need to add vision (`mmproj`) to a model that is already installed.

All facts below are verified against `docs/INSTALLING_MODELS.md`,
`docs/BINDING_CUSTOM_MODEL_CONFIG.md` and
`src/lollms_client/llm_bindings/llama_cpp_server/`.

---

## 1. Model directory layout

The `llama_cpp_server` binding stores GGUF files in **`models_path`**
(default `data/models/llama_cpp_models`) and binaries in **`binaries_path`**
(default `data/bin/llama_cpp_bin`).

Every model is addressed by its **basename**. llama.cpp servers, the multimodal
registry, and the model listing all key on the **filename**, never on a repo
subfolder. Downloads are therefore **flattened** to the folder root.

```text
data/models/llama_cpp_models/        ← models_path
├── Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
├── Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf
├── mmproj-BF16.gguf
└── Model-Q4_K_M.gguf
```

### Three repo shapes you will meet

```text
# 3.1 Flat
repo/Model-Q4_K_M.gguf
repo/mmproj-Model-BF16.gguf

# 3.2 Quant subfolders (unsloth-style)
repo/UD-Q8_K_XL/Model-UD-Q8_K_XL-00001-of-00002.gguf
repo/UD-Q4_K_M/Model-UD-Q4_K_M.gguf
repo/mmproj-BF16.gguf

# 3.3 Split shards
repo/Model-Q5_K_M-00001-of-00003.gguf
repo/Model-Q5_K_M-00002-of-00003.gguf
repo/Model-Q5_K_M-00003-of-00003.gguf
```

---

## 2. Three ways to install

### A. `pull_model` — explicit repo + file (primary API)

| Parameter | Required | Meaning |
|---|---|---|
| `repo_id` | ✅ | Hugging Face repo, e.g. `unsloth/Qwen4-35B-A3B-GGUF` |
| `filename` | ✅ | GGUF filename — **include the subfolder** and the **first shard** |
| `mmproj_repo_id` | — | Projector repo; defaults to `repo_id` |
| `mmproj_filename` | — | Projector filename to download **and auto-bind** |

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

mgr = LollmsLLMBindingManager()
binding = mgr.create_binding("llama_cpp_server", models_path="data/models/llama_cpp_models")

result = binding.pull_model(
    repo_id="unsloth/Qwen4-35B-A3B-GGUF",
    filename="UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
    mmproj_filename="mmproj-BF16.gguf",
)
print(result)
```

`pull_model` accepts a `callback` reporting `status`, `completed`, `total` so you
can render a progress bar.

### B. Zoo templates — curated one-click installs

`description.yaml` ships `commands.pull_model.templates`; `zoo.yaml` (via
`get_zoo()`) catalogues models with `repo`, `variants` (file/quant/size),
`context_size`, and `mmproj_files`.

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

mgr = LollmsLLMBindingManager()
desc = next(b for b in mgr.get_available_bindings() if b["binding_name"] == "llama_cpp_server")
pull = next(c for c in desc["commands"] if c["name"] == "pull_model")
for tpl in pull.get("templates", []):
    print(tpl["name"], "->", tpl["parameters"])   # parameters == pull_model kwargs
```

```python
zoo = binding.get_zoo()
binding.download_from_zoo(index=0, model_id="unsloth/Qwen4-35B-A3B-GGUF")
```

### C. List what is installed

```python
models = binding.list_models()          # recurses into subfolders
projectors = binding.list_mmproj_models()
```

---

## 3. Split shards and subfolders

- **Split shards.** Name only the **first** shard
  (`…-00001-of-000NN.gguf`). The binding detects the `-000NN-of-000NN` pattern
  and fetches every sibling automatically. Loading treats the shard set as one
  model; the model list shows only the first shard, so the displayed size is the
  first shard only.
- **Quant subfolders.** Pass the subfolder-qualified filename
  (`UD-Q4_K_M/Model-UD-Q4_K_M.gguf`). It downloads from that subfolder and is
  then flattened to the models root.
- **Flattening.** Every downloaded file goes through
  `_flatten_into_models_dir()`: it moves the file to `models_path/<basename>`,
  prunes now-empty intermediate folders, and is idempotent (an already-flattened
  file is reused on resume).
- **Discovery recurses**, so models you placed manually in subfolders are still
  listed, reported by their folder-relative path.

---

## 4. Vision projectors (`mmproj`)

A vision-capable GGUF needs a projector (`mmproj-*.gguf`) that decodes images
into the language model's token space. **A model installed without its projector
is text-only.** The projector must come from the **same repository** as the
model; a projector from a different family loads but produces garbage.

### 4.1 Attach at download time (one shot)

Pass `mmproj_filename` to `pull_model`. It is downloaded, flattened, and
**auto-bound** via `bind_multimodal_model(model_basename, mmproj_basename)` —
no second command:

```python
binding.pull_model(
    repo_id="unsloth/Qwen4-35B-A3B-GGUF",
    filename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf",
    mmproj_filename="mmproj-BF16.gguf",
)
```

### 4.2 Add an mmproj to an already-installed model

`bind_multimodal_model` **only records** the model → projector association in the
vision registry and restarts a running server with `--mmproj`. It downloads
nothing.

**Step 1 — put the projector in `models_path`** (validation is by basename):

```text
data/models/llama_cpp_models/
├── Model-Q4_K_M.gguf
└── mmproj-Model-BF16.gguf
```

**Step 2 — bind it:**

| Parameter | Required | Value |
|---|---|---|
| `model_name` | ✅ | model **basename**, e.g. `Model-Q4_K_M.gguf` |
| `mmproj_name` | ✅ | projector **basename**, e.g. `mmproj-Model-BF16.gguf` |

```python
print(binding.bind_multimodal_model("Model-Q4_K_M.gguf", "mmproj-Model-BF16.gguf"))
# -> {"status": True, "message": "Bound 'Model-Q4_K_M.gguf' <-> 'mmproj-Model-BF16.gguf'"}
```

Behaviour, in order: rejects empty arguments → strips any path and uses the
basename → verifies both files exist in `models_path` → writes
`{model_basename: mmproj_basename}` into the vision registry and sets
`vision_enabled = True` → kills and reloads the model's server if it is running
so `--mmproj` takes effect.

**Step 3 — verify**: send an image. A correctly bound model describes it; a
text-only or mismatched setup ignores image content.

| Symptom | Cause | Fix |
|---|---|---|
| `Projector '<name>' not found in <models_path>` | File not in the models folder, or a path was passed | Copy it into `models_path`; pass only the filename |
| `Model '<name>' not found in <models_path>` | Display name used instead of the `.gguf` basename | Use the exact `*.gguf` filename |
| Binding succeeds but images ignored | Model is not vision-capable, or projector family mismatch | Use `mmproj-*.gguf` from the **same** repo |
| Still text-only after binding | Bound while the server was down and never reloaded | Load/chat once; it starts with `--mmproj` |

### 4.3 Naming-convention auto-detect

With `multimodal: true` (the default) the binding probes for a projector by
convention (`model.mmproj.gguf`, `mmproj-model.gguf`, …). Set
`multimodal: false` on text-only models to skip probing.

---

## 5. Configure the model profile after installing

A downloaded file is just bytes. To run it, declare a model profile. Essential
`llama_cpp_server` `model_input_parameters`:

| Key | Default | Tip |
|---|---|---|
| `model_name` | `""` | The GGUF **basename** |
| `ctx_size` | `16384` | Match the model's max context; larger = more VRAM |
| `n_gpu_layers` | `-1` | `-1` = all layers on GPU, `0` = CPU only |
| `n_parallel` | `1` | Parallel decode slots |
| `flash_attn` | `false` | Enable for supported GPUs/builds |
| `mmap` / `mlock` | `true` / `false` | Weight residency strategy |
| `tensor_split` | `null` | e.g. `"0.6,0.4"` across GPUs |
| `multimodal` | `true` | Disable to skip mmproj probing |

```python
from lollms_client import LollmsClient

client = LollmsClient(
    llm_binding_profiles={
        "cpp": {
            "binding_name": "llama_cpp_server",
            "binding_config": {"models_path": "data/models/llama_cpp_models"},
        },
    },
    llm_model_profiles={
        "vision": {
            "binding_profile_name": "cpp",
            "model_name": "Model-Q4_K_M.gguf",
            "vision_enabled": True,
            "forced_context_size": 32768,
            "is_default": True,
        },
    },
)
```

---

## 6. Choosing a quantisation

| Quant | Size per 1B params | Use |
|---|---|---|
| `Q8_K_XL` / `Q8_0` | ~1 GB | Highest quality, most memory |
| `Q6_K` | ~0.8 GB | Near-Q8 quality |
| `Q5_K_M` | ~0.7 GB | Balanced |
| `Q4_K_M` | ~0.6 GB | **Recommended default** |
| `Q3_K_M` / `IQ3` | ~0.45 GB | Tight memory |
| `IQ2` / `Q2_K` | ~0.35 GB | Extreme squeeze, quality loss |

Mixture-of-Experts models (`A3B`, `A22B`) compute only active experts per token,
so they run fast even when large — but the whole file must still fit in
RAM/VRAM. Start at `Q4_K_M`.

---

## 7. Custom / non-GGUF models

For any other provider or a bespoke model, the path is always the same: declare
a binding profile describing *how to reach* the engine and a model profile
describing *which model* plus its behaviour flags. See
`docs/BINDING_CUSTOM_MODEL_CONFIG.md` for the full procedure; the compact rule is
transport keys → `binding_config`, model keys → the model profile.

---

## 8. Quick reference

| Task | API |
|---|---|
| Pull by repo + file | `binding.pull_model(repo_id, filename, mmproj_filename=...)` |
| Pull by zoo index | `binding.download_from_zoo(index, model_id=...)` |
| Bind a projector | `binding.bind_multimodal_model(model_name, mmproj_name)` |
| List installed models | `binding.list_models()` |
| List projectors | `binding.list_mmproj_models()` |
| Load / unload | `binding.load_model(name)` / `binding.unload_model(name)` |
| Update llama.cpp binaries | `update` command |
| List zoo templates | `description.yaml` → `commands.pull_model.templates` |

## Deep References
Load these from the repository when you need exhaustive detail:
- `docs/INSTALLING_MODELS.md` — the authoritative GGUF install guide (zoo, shards, mmproj)
- `docs/BINDING_CUSTOM_MODEL_CONFIG.md` — configuring a custom model profile
- `docs/UNIVERSAL_MODEL_PROFILES.md` — per-model context size, templates, capabilities
- `src/lollms_client/llm_bindings/llama_cpp_server/zoo.yaml` — the curated model catalogue
