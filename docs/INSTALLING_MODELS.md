
# Installing Models (GGUF) with the `llama_cpp_server` Binding

This guide explains how to download/install GGUF models — from a one-click zoo template, from the `pull_model` command, or from any arbitrary Hugging Face repo — and how the binding handles the tricky repository layouts (quantisation **subfolders**, **split shards**, and **vision projectors**).

> **TL;DR** — to install `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q8_K_XL, split + vision):
>
> | Parameter | Value |
> |-----------|-------|
> | `repo_id` | `unsloth/Qwen4-35B-A3B-GGUF` |
> | `filename` | `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` |
> | `mmproj_filename` | `mmproj-BF16.gguf` |
>
> The second shard is fetched automatically; everything is flattened into the models folder and the projector is bound to the model.

---

## 1. Where models live

The binding stores GGUF files in **`models_path`** (default `data/models/llama_cpp_models`). Every model is addressed by its **basename** (`Qwen-...-00001-of-00002.gguf`), because llama.cpp servers, the multimodal registry, and the model list all key on the filename — not on a repo subfolder. Downloads are therefore **flattened** to that folder's root (see §5).

| Instance setting (`global_input_parameters`) | Default | Meaning |
|---|---|---|
| `models_path` | `data/models/llama_cpp_models` | Folder holding all `.gguf` models |
| `binaries_path` | `data/bin/llama_cpp_bin` | Folder holding the `llama-server` binary (see the `update` command) |

---

## 2. Three ways to install a model

### A. One-click zoo template (easiest)

`description.yaml` ships **`templates`** for popular models. In the UI, open the binding's command panel and pick a template under **Pull Model**; it pre-fills every parameter. From Python:

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

mgr = LollmsLLMBindingManager()
binding = mgr.create_binding("llama_cpp_server", models_path="data/models/llama_cpp_models")

# Discover curated templates for the pull_model command
desc = next(b for b in mgr.get_available_bindings() if b["binding_name"] == "llama_cpp_server")
pull = next(c for c in desc["commands"] if c["name"] == "pull_model")
for tpl in pull.get("templates", []):
    print(tpl["name"], "->", tpl["parameters"])

# A template's `parameters` are exactly the pull_model kwargs:
tpl = pick_a_template(pull)
binding.pull_model(**tpl["parameters"])
```

### A. `pull_model` command (UI or API)

The command signature (declared in `description.yaml`):

| Parameter | Required | Description |
|---|---|---|
| `repo_id` | ✅ | Hugging Face repository id, e.g. `unsloth/Qwen4-35B-A3B-GGUF` |
| `filename` | ✅ | GGUF filename — **include the subfolder** and the **first shard** for split models |
| `mmproj_repo_id` | — | Repo for the vision projector; defaults to `repo_id` |
| `mmproj_filename` | — | Projector filename to download and bind |

It reports progress via a `callback` (`status`, `completed`, `total`) so the UI can show a progress bar.

### B. The `download_from_zoo` command

`zoo.yaml` (read via `get_zoo()`) catalogues curated models with `repo`, `variants` (file/quant/size), `context_size`, and `mmproj_files`. `download_from_zoo(index, model_id=...)` flattens to a stable variant index and calls `pull_model` with the right repo/file/mmproj:

```python
zoo = binding.get_zoo()
binding.download_from_zoo(index=0, model_id="unsloth/Qwen4-35B-A3B-GGUF")
```

---

## 3. Repository layouts you will meet

Real GGUF repos come in three shapes. The binding handles all of them.

### 3.1 Flat repo (one folder, one file)

```
repo/
  Model-Q4_K_M.gguf
  mmproj-Model-BF16.gguf        # optional
```

```
repo_id  = "bartowski/Some-Model-GGUF"
filename = "Model-Q4_K_M.gguf"
mmproj_filename = "mmproj-Model-BF16.gguf"   # only for vision models
```

### 3.2 Quantisation subfolders

Many publishers (e.g. `unsloth/*`) put **each quant in its own folder**:

```
repo/
  UD-Q8_K_XL/   Model-UD-Q8_K_XL-00001-of-00002.gguf
                Model-UD-Q8_K_XL-00002-of-00002.gguf
  UD-Q4_K_M/    Model-UD-Q4_K_M.gguf
  mmproj-BF16.gguf            # projector at repo root
```

Pass the **subfolder-qualified** filename:

```
repo_id  = "unsloth/Qwen4-35B-A3B-GGUF"
filename = "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
```

The file is downloaded from the subfolder and then **flattened** into `models_path` (so it becomes `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` at the root).

### 3.3 Split shards

Large models are split into numbered shards: `…-00001-of-00003.gguf`, `…-00002-of-00003.gguf`, `…`. **You only name the first shard** — the binding detects the `-000NN-of-000NN` pattern and downloads every sibling automatically. Loading treats the shard set as one model; the model list shows only the first shard.

```
filename = "Model-Q5_K_M-00001-of-00003.gguf"   # 00002, 00003 fetched automatically
```

---

## 4. Vision models (multimodal projectors)

A vision-capable GGUF needs a **projector** (`mmproj-*.gguf`) — it is what decodes images into the token space the language model understands. **A model installed without its projector is text-only**; it cannot "see" images until you attach one. There are two moments you can attach it:

1. **At download time** — pass `mmproj_filename` to `pull_model`; it is downloaded, flattened, and auto-bound (§4.1).
2. **After the fact** — if you already installed the model (text-only), add the projector later with the `bind_multimodal_model` command (§4.2).

> **Rule of thumb**: the projector must come from the **same repository** as the model (same architecture). A projector from a different model family will load but produce garbage or fail — always grab `mmproj-*.gguf` from the model's own repo.

### 4.1 Attach the projector at download time (one shot)

Give `pull_model` the projector and it is downloaded, flattened next to the model, and **bound automatically** — no second command:

```python
binding.pull_model(
    repo_id="unsloth/Qwen4-35B-A3B-GGUF",
    filename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf",   # the model file
    mmproj_filename="mmproj-BF16.gguf",                  # same repo by default
    # mmproj_repo_id="..."  # only if the projector lives in a different repo
)
```

Under the hood, after the mmproj is flattened, `pull_model` calls
`bind_multimodal_model(model_basename, mmproj_basename)` for you (see the `_flatten_into_models_dir` + bind step). The `description.yaml` also ships **one-click templates** that fill all of these fields for known vision models.

### 4.2 Add an mmproj to an already-installed model (the common case)

You already have `Model-Q4_K_M.gguf` installed and running, and now want to add vision. This is exactly what **`bind_multimodal_model`** is for. It only *records* the model → projector association in the vision registry and, if the server is running, restarts it with `--mmproj`. It does **not** download anything — the projector file must be present first.

**Step 1 — make sure the projector file is in the models folder.**
`bind_multimodal_model` validates that both files exist **by basename in `models_path`**, so copy the `.mmproj.gguf` there (do not leave it in a random directory):

```
data/models/llama_cpp_models/            ← models_path
├── Model-Q4_K_M.gguf                     ← already installed
└── mmproj-Model-BF16.gguf               ← add the projector here
```

**Step 2 — run the command** (UI *Commands* tab → **Bind Multimodal Model**, or programmatically):

| Parameter | Required | Value |
|---|---|---|
| `model_name` | ✅ | GGUF model **basename**, e.g. `Model-Q4_K_M.gguf` |
| `mmproj_name` | ✅ | Projector **basename**, e.g. `mmproj-Model-BF16.gguf` |

```python
binding.bind_multimodal_model("Model-Q4_K_M.gguf", "mmproj-Model-BF16.gguf")
# -> {"status": True, "message": "Bound 'Model-Q4_K_M.gguf' ? 'mmproj-Model-BF16.gguf'"}
```

What it does, in order:
1. Rejects empty `model_name` / `mmproj_name` with a clear error.
2. Strips any path and uses the **basename** of each argument.
3. Verifies `models_path/model_name` and `models_path/mmproj_name` both exist (otherwise returns `not found in <models_path>`).
4. Writes `{ model_basename: mmproj_basename }` into the vision registry and sets `vision_enabled = True`.
5. If that model's server is currently running, **kills it and reloads** it so the new `--mmproj <file>` flag takes effect; if it is not running, the binding simply takes effect the next time the model is loaded.

**Step 3 — if you don't yet have the projector file.** Run `pull_model` (§4.1) passing the **same** `filename` you already have (the HF cache makes the re-check cheap) **plus** `mmproj_filename`; it downloads + flattens + binds in one go. Alternatively download the `.mmproj.gguf` by any means, drop it in `models_path`, and run Step 2.

**Step 4 — verify.** Send an image to the model; a correctly bound, vision-capable model will describe it. A text-only model (or a mismatched projector) ignores image content.

#### Gotchas for post-hoc binding

| Symptom | Cause | Fix |
|---|---|---|
| `Projector '<name>' not found in <models_path>` | mmproj not in the models folder, or a path was passed instead of the basename | Copy the file into `models_path`; pass only the filename |
| `Model '<name>' not found in <models_path>` | Used the display name instead of the `.gguf` basename | Use the exact `*.gguf` filename |
| Binding succeeds but image is ignored | Model is not actually vision-capable, or projector is from a different family | Use the `mmproj-*.gguf` from the **same** repo as the model |
| Projector set but old server still text-only | You bound it while the model was **not** running, then it's still cached | Load/chat with the model; it starts with `--mmproj`. If it was running, the command already restarted it |

### 4.3 Auto-detection (naming convention)

Even without an explicit binding, the binding probes for a projector by naming convention (`model.mmproj.gguf`, `mmproj-model.gguf`, …) when `multimodal: true` (the default). Set `multimodal: false` on text-only models to skip projector probing entirely. Use `binding.list_mmproj_models()` to enumerate projectors currently present in `models_path`.

---

## 5. How downloads are stored (flattening)

Hugging Face mirrors the repo's folder layout, so `sub/dir/model.gguf` would normally land at `models_path/sub/dir/model.gguf`. Because the whole system keys on the **basename**, `pull_model` runs every downloaded file through `_flatten_into_models_dir()`:

- Moves the file to `models_path/<basename>`.
- Prunes the now-empty intermediate folders.
- Is idempotent (already-at-root files are untouched; a resume with an existing flattened file reuses it).

Model discovery (`list_models`) and projector discovery (`list_mmproj_models`) **recurse** into subfolders, so models placed manually in subfolders are still listed (their `model_name` is reported as the folder-relative path).

---

## 6. Choosing a quantisation (RAM/VRAM budget)

| Quant | Typical size (per 1B params) | Use |
|---|---|---|
| `Q8_K_XL` / `Q8_0` | ~1 GB | Highest quality, most memory |
| `Q6_K` | ~0.8 GB | Near-Q8 quality |
| `Q5_K_M` | ~0.7 GB | Balanced |
| `Q4_K_M` | ~0.6 GB | **Recommended default** — good quality/size |
| `Q3_K_M` / `IQ3` | ~0.45 GB | Tight memory |
| `IQ2` / `Q2_K` | ~0.35 GB | Extreme squeeze, quality loss |

For **Mixture-of-Experts** models (e.g. `A3B`, `A22B`), only the active experts compute per token, so they run fast even when large — but the **whole file must still fit in RAM/VRAM** to load. Start with `Q4_K_M`; move to `Q8_K_XL` only if you have headroom.

> The size shown in the UI list is the **first shard only**. Add the shards (visible in the HF folder) for the true total.

---

## 7. After installing: configure the profile

A downloaded file is just bytes on disk. To *run* it, define a model profile (per-model launch knobs). See **[BINDING_CUSTOM_MODEL_CONFIG.md](./BINDING_CUSTOM_MODEL_CONFIG.md)** for the full procedure. The essential `model_input_parameters`:

| Key | Default | Tip |
|---|---|---|
| `model_name` | `""` | The GGUF basename |
| `ctx_size` | `16384` | Match the model's max context; larger = more VRAM |
| `n_gpu_layers` | `-1` | `-1` = all layers on GPU; `0` = CPU only |
| `n_parallel` | `1` | Parallel decode slots |
| `flash_attn` | `false` | Enable for supported GPUs/builds |
| `mmap` / `mlock` | `true` / `false` | Weight residency strategy |
| `tensor_split` | `null` | e.g. `"0.6,0.4"` across GPUs |
| `multimodal` | `true` | Disable to skip mmproj probing on text models |

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Model doesn't appear in the list | Placed in a deeply nested folder before the fix, or wrong `models_path` | `list_models` now recurses; confirm `models_path` points at the right folder |
| `404` on download | Subfolder omitted from `filename` | Include the full `sub/folder/file.gguf` path as shown in HF |
| Only one shard downloaded | Named a non-first shard | Always name the `-00001-of-000NN.gguf` shard |
| Vision not working | No projector bound / incompatible | Pass `mmproj_filename`, or run `bind_multimodal_model`; check the projector matches the base model |
| `update` command errors | Stale binding / binaries | Ensure `lollms_client` is updated; run the `update` command to refresh `llama-server` |
| Out-of-memory on load | Quant too large for RAM/VRAM | Pick a smaller quant (§6) or lower `ctx_size` / raise `n_gpu_layers` split |

---

## Quick reference

| Task | API / command |
|---|---|
| List curated templates | `description.yaml` → `commands.pull_model.templates` |
| Pull by repo + file | `binding.pull_model(repo_id, filename, mmproj_filename=...)` |
| Pull by zoo index | `binding.download_from_zoo(index, model_id=...)` |
| Bind a projector | `binding.bind_multimodal_model(model_name, mmproj_name)` |
| List installed models | `binding.list_models()` |
| List projectors | `binding.list_mmproj_models()` |
| Load / unload a model | `binding.load_model(name)` / `binding.unload_model(name)` |
| Update llama.cpp binaries | `update` command |
