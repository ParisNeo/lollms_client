
---
name: Lollms Binding Commands & description.yaml
description: Read a binding's description.yaml to discover global params, per-model params, and runnable commands, then invoke a command correctly.
author: ParisNeo
version: 1.0.0
category: lollms_client/foundation
tags: [lollms_client, bindings, description.yaml, commands, configuration, wizard, schema]
visibility: loadable
modifiable: true
---

# Lollms Binding Commands & `description.yaml`

**When to use this skill**
- You need to discover what a binding exposes: config fields and callable commands.
- You want to run a binding command (e.g. `pull_model`, `update`, `bind_multimodal_model`) from Python or from a UI.
- You are writing a binding or a new command and need the exact manifest contract.

---

## 1. Where the truth lives

Every binding folder ships a **`description.yaml`**:

```
src/lollms_client/<modality>_bindings/<binding_name>/description.yaml
```

`<modality>` ∈ `llm | tti | tts | stt | ttm | ttv | rag | tools` (see `BINDING_TYPES` in `lollms_bindings_utils.py`).

The manifest is split into **three declaration blocks**:

| Block | Purpose | Where the values go |
|---|---|---|
| `global_input_parameters` | How to reach/host the engine | `binding_config` (once per binding alias) |
| `model_input_parameters` | Model identity + per-model launch knobs | per **profile** (one dict per model) |
| `commands` | Executable maintenance operations | `binding.<name>(**params)` |

> `model_input_parameters` is canonical. The engine also merges a legacy `model_profiles_input_parameters` block, deduplicated by name. New bindings declare everything under `model_input_parameters` only.

Each parameter entry: `name`, `type` (`str|int|float|bool`), `description`, `mandatory`, `default`, optional `options`.

---

## 2. Reading the manifest at runtime

### Without instantiating a binding (discovery)

```python
from lollms_client.lollms_bindings_utils import list_bindings, get_binding_desc

print(list_bindings("llm"))                        # ['claude', 'gemini', 'llama_cpp_server', ...]
desc = get_binding_desc("llama_cpp_server", "llm") # parsed description.yaml dict
print([c["name"] for c in desc.get("commands", [])])
```

`get_binding_desc` reads `binding_config.py::get_binding_desc()` if present, else `description.yaml` — zero side effects.

### Through the manager

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

bindings = LollmsLLMBindingManager().get_available_bindings()
llama = next(b for b in bindings if b["binding_name"] == "llama_cpp_server")
print(llama.get("global_input_parameters", []))
print(llama.get("model_input_parameters", []))
print([c["name"] for c in llama.get("commands", [])])
```

### On an instantiated binding

`LollmsBaseBinding.__init__` loads the manifest into `self.description`. Use `get_command_help()` for UI-ready metadata:

```python
help_list = binding.get_command_help()             # all commands
one       = binding.get_command_help("pull_model") # one command or None
```

Each help dict has `name`, `title`, `description`, `parameters`, `output`, `callback`, `templates`, and **`invocable`** (`callable(getattr(binding, name))`).

### Headless config API (`lollms_config_api.py`)

| Function | Returns |
|---|---|
| `discover_bindings(modality)` | available binding names |
| `get_binding_schema(binding_name, modality)` | global+model param schema (minus `model_name`) |
| `get_model_profile_schema(modality, binding_name)` | per-profile params only |
| `get_binding_commands(modality, binding_name)` | declared `commands` list |

---

## 3. The `commands` block

```yaml
commands:
  - name: pull_model                 # method name on the binding
    title: Pull Model from Hugging Face
    description: "Downloads a GGUF model (and optional mmproj) from Hugging Face Hub."
    interactive: false               # true ⇒ optional params collected mid-run via request_input
    parameters:
      - name: repo_id
        type: str
        description: "Hugging Face repository ID."
        mandatory: true
      - name: mmproj_filename
        type: str
        mandatory: false
    output:                          # documents the returned dict
      - {name: status, type: bool}
      - {name: message, type: str}
    callback:                        # documents the progress dict
      - {name: status, type: str}
      - {name: completed, type: int}
      - {name: total, type: int}
    templates:                       # one-click parameter presets
      - name: Some Model
        description: short note
        size: "14 GB (Q4_K_M)"
        parameters:
          repo_id: org/repo
          filename: model-Q4_K_M.gguf
```

**Command-name rule:** `name` is both the command id **and** the binding method name. `foo` ⇒ `binding.foo(**params)`.

---

## 4. Implementing a command on the binding

```python
def pull_model(
    self,
    repo_id: str,
    filename: str,
    mmproj_repo_id: Optional[str] = None,
    mmproj_filename: Optional[str] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
    **kwargs,
) -> dict:
    ...
    if progress_callback:
        progress_callback({"status": "downloading", "message": f"Downloading {filename}",
                           "completed": 0, "total": 100})
    return {"status": True, "message": f"Downloaded '{filename}'"}
```

### Return contract

Return a dict with `status` (bool) and `message` (str), optionally `error`:

```python
{"status": True,  "message": "Installed release 'b6000'."}
{"status": False, "message": "Release lookup failed: ..."}
```

The runner also interprets a plain `bool`, and any dict with truthy `error`/`status is False` as a failure. **Never raise for expected failures** — return `status: False`.

### Injected hooks (declared in the method signature)

- **`callback(data)` / `progress_callback(data)`** — progress dict, typically `{status, message, completed, total}` (some bindings use `stage/downloaded/total`). CLI prints message + %, GUIs drive a progress bar.
- **`request_input(spec)`** — mid-run interactive prompt:

```python
answer = request_input({
    "title": "Bind a vision projector",
    "message": "Select the model and the projector to associate.",
    "fields": [
        {"name": "model_name", "label": "Model", "type": "select",
         "options": ["a.gguf"], "required": True, "help": "1 found."},
        {"name": "mmproj_name", "label": "Projector", "type": "text", "required": True},
    ],
})
# answer = {"model_name": "...", "mmproj_name": "..."}   or None if cancelled
```

Field types: `select | bool | int(number) | float | text(textarea)`.

Mark `interactive: true` in the manifest when the command asks for optional params mid-run — the wizard then defers them instead of prompting up front.

---

## 5. How the consumers run commands

**CLI wizard** — `_commands_menu` → `_execute_binding_command` (`lollms_config_cli_env.py`):

1. Template picker (`_choose_command_template`) if `templates` exist.
2. `_collect_command_params`: custom mode prompts all params; template mode uses the template + declared defaults and only prompts missing mandatory ones.
3. `_render_command_summary` → Execute / Cancel.
4. `_run_command_capture_output`: builds the binding config strictly scoped to its alias (`_binding_config_from_alias`), introspects the method, injects `callback` / `request_input`, runs under captured stdout/stderr, interprets the return dict.
5. `_render_command_outcome` + post-run **Validate / Modify & re-run**.

**GUI** — `lollms_code/gui/settings_page.py` loads `commands` from the manifest, instantiates a temp binding, runs `getattr(binding, name)(**params, progress_callback=..., request_input=...)`.

**Host app** — call the binding method directly after reading the manifest, or drive a form from `get_binding_schema` / `get_model_profile_schema`.

---

## 6. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Command not listed | Missing `commands:` entry in `description.yaml` | Declare it with at least `name` |
| `... does not implement 'foo'` | `name` doesn't match a method on the binding | Add `def foo(...)` |
| UI greys out a command | `get_command_help()["invocable"]` is False | Implement the method |
| User is prompted twice | `interactive: true` missing on a command that asks via `request_input` | Mark it interactive |
| Template still prompts | Mandatory param missing from template | Add it to `templates[].parameters` |
| Config leaks between aliases | Catch-all prefix strip | Rely on `_binding_config_from_alias` (strict alias scope) |
| Rendering "instantiating" crash on load | Calling network I/O in `resource_footprint()` | Keep it in-memory only |

---

## Deep References
- `docs/BINDING_COMMANDS.md` — full command + manifest guide
- `docs/BINDING_CUSTOM_MODEL_CONFIG.md` — profile/zoo configuration workflow
- `src/lollms_client/lollms_base_binding.py` — `_load_description`, `get_command_help`
- `src/lollms_client/lollms_bindings_utils.py` — `list_bindings`, `get_binding_desc`, `BINDING_TYPES`
- `src/lollms_client/lollms_config_cli_env.py` — `_get_binding_commands`, `_commands_menu`, `_execute_binding_command`, `_run_command_capture_output`
- `src/lollms_client/lollms_config_api.py` — `get_binding_schema`, `get_model_profile_schema`, `get_binding_commands`
- `src/lollms_client/llm_bindings/llama_cpp_server/description.yaml` — full command example
- `src/lollms_client/ttm_bindings/acestep_cpp/description.yaml` — second command example
