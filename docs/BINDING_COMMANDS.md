
# Binding Commands & `description.yaml` — The Complete Guide

Every `lollms_client` binding (LLM, TTI, TTS, STT, TTM, TTV, RAG, tools/MCP, connection) ships a single YAML manifest: **`description.yaml`**. That manifest is the binding's self-description — it declares the parameters the user configures and the **commands** the binding can execute. Nothing in the wizard, the GUI settings page, or a host application needs to hard-code a binding's capabilities: everything is discovered from the manifest at runtime.

This guide covers:

1. The three declaration blocks of `description.yaml` (global params, per-model params, commands).
2. How the manifest is loaded and exposed by the binding and by the manager.
3. The **commands** contract — how a binding implements a command, its return shape, and the two injected hooks (`callback`, `request_input`).
4. How the CLI wizard, the headless config API, and the GUI consume the manifest.
5. A worked example (the `llama_cpp_server` binding) and the `acestep_cpp` alternative.

---

## 1. The anatomy of `description.yaml`

A manifest lives at:

```
src/lollms_client/<modality>_bindings/<binding_name>/description.yaml
```

with `<modality>` in `llm`, `tti`, `tts`, `stt`, `ttm`, `ttv`, `rag`, `tools` (see the `BINDING_TYPES` map in `lollms_bindings_utils.py`).

### 1.1 Metadata (informational)

```yaml
title: LlamaCpp Server (Enhanced)
author: ParisNeo
version: 1.0.0
description: |
  Free-form, multi-line description used by the catalogue UI and docs.
```

### 1.2 Tier 1 — `global_input_parameters` (binding-instance config)

Settings that describe **how to reach or host the engine**, shared by every model the binding runs. These are passed to the binding constructor as `binding_config` (or direct kwargs) and stored once per binding alias.

```yaml
global_input_parameters:
  - name: host
    type: str
    description: "Interface to bind the server to."
    mandatory: false
    default: "localhost"
  - name: max_active_models
    type: int
    description: "Maximum simultaneous model servers (-1 = unlimited)."
    mandatory: false
    default: 1
  - name: server_log_depth
    type: int
    informational: true           # shown in UI but not a runnable launch knob
    description: "Maximum lines returned by get_server_logs."
    default: 500
```

Each parameter entry supports:

| Key | Meaning |
|---|---|
| `name` | Parameter key (snake_case). This is the kwarg the binding `__init__` receives. |
| `type` | `str`, `int`, `float`, `bool` (drives coercion and the widget choice). |
| `description` | Help text shown in tooltips / prompts. |
| `mandatory` | When `true`, the wizard refuses to proceed without a value. |
| `default` | Seed value; also used by headless API consumers when a value is absent. |
| `options` | Optional closed list (rendered as a dropdown). |
| `informational` | Marked for display but not a startup-critical knob. |

### 1.3 Tier 2 — `model_input_parameters` (per-profile config)

Settings that describe **which model** and **how to launch it** — the model identity plus every per-model runtime knob. These belong to a **profile**: you can run the same binding instance against several models, each with its own `ctx_size`, `n_gpu_layers`, `flash_attn`, etc.

```yaml
model_input_parameters:
  - name: model_name
    type: str
    description: "Filename of the GGUF model to load on startup."
    default: ""
  - name: ctx_size
    type: int
    description: "Per-model context window size (tokens)."
    default: 16384
  - name: n_gpu_layers
    type: int
    description: "Transformer layers offloaded to GPU (-1 = all, 0 = CPU only)."
    default: -1
  - name: reasoning
    type: str
    description: "Activates reasoning mode at the server level."
    default: "off"
    options: ["off", "on"]
```

> **Canonical vs legacy.** `model_input_parameters` is the single canonical block (it replaced the old split between `model_*` and `model_profiles_*`). The configuration engine merges `model_input_parameters` **and** a legacy `model_profiles_input_parameters` block, deduplicating by name — so third-party bindings that still split their knobs are honoured, but new bindings must declare everything here.

The wizard maps a profile's non-framework keys (`model_name`, `vision_enabled`, `is_default`, … are framework-managed) into the binding's `kwargs`; the binding reads them verbatim.

Some modalities also declare a modality-specific parameter block (e.g. `generate_music_parameters` for `ttm`). Those describe the *call* arguments (prompt, lyrics, format), not the profile — they are not merged by the profile schema.

### 1.4 The `commands` block (executable capabilities)

Commands are operations the binding can **do** on demand — not inference, but maintenance and setup: install binaries, download a model, fuse an mmproj, unload a model, build from source, etc. Each command maps 1:1 to a method on the binding instance **with the same name**.

```yaml
commands:
  - name: pull_model                       # ⇒ binding.pull_model(**params)
    title: Pull Model from Hugging Face     # short label for buttons
    description: "Downloads a GGUF model (and optional mmproj) from Hugging Face Hub."
    parameters:
      - name: repo_id
        type: str
        description: "Hugging Face repository ID."
        mandatory: true
      - name: filename
        type: str
        description: "GGUF filename (first shard for split models)."
        mandatory: true
      - name: mmproj_filename
        type: str
        description: "Projector filename to download and bind (optional)."
        mandatory: false
    output:                                 # documents the returned dict
      - name: status
        type: bool
      - name: message
        type: str
    callback:                               # documents progress dict keys
      - name: status
        type: str
      - name: completed
        type: int
      - name: total
        type: int
    templates:                              # ready-made param combinations
      - name: Qwen3-VL 32B Thinking (vision + reasoning)
        description: Vision + chain-of-thought reasoning.
        size: "19.5 GB (Q4_K_M)"
        parameters:
          repo_id: bartowski/Qwen_Qwen3-VL-32B-Thinking-GGUF
          filename: Qwen_Qwen3-VL-32B-Thinking-Q4_K_M.gguf
```

Command entry keys:

| Key | Meaning |
|---|---|
| `name` | Command id **and** the method name on the binding (`binding.<name>(**params)`). Required. |
| `title` | Human label for the button/menu. Falls back to `name`. |
| `description` | Help text. |
| `interactive` | When `true`, optional parameters without a default are **not** prompted up-front; the command asks for them mid-run via `request_input` with a richer (dynamic) prompt. |
| `parameters` | List of `{name, type, description, mandatory, required, default, options}`. |
| `output` | Optional documentation of the returned dict fields. |
| `callback` | Optional documentation of the progress-callback dict fields. |
| `validate` | Optional declarative validation rules for the command's arguments. See §1.5. |
| `templates` | Optional list of `{name, description, size, parameters{}}` presets. A chosen template pre-fills the parameters and lets the command run |

### 1.5 Declarative argument validation — the `validate:` block

A command may carry a `validate:` block describing argument rules in a
UI-agnostic, host-agnostic way. Any front-end (CLI wizard, GUI dialog, headless
API consumer) can then reject bad arguments **before** calling the method —
the validation logic lives in the manifest, not in each consumer.

```yaml
commands:
  - name: rotate_key
    parameters:
      - name: key_name
        type: str
        mandatory: true
    validate:
      required_any: [key_name]          # at least one of these must be non-empty
      pattern:
        key_name: "^[A-Za-z0-9_-]+$"
      min_length:
        key_name: 3
      max_length:
        key_name: 64
      choices:
        key_name: [prod, staging, dev]  # value must be in this static list
      custom: check_rotate_key_args     # NAME of a callable on the binding (host resolves it)
      enforce: true                     # false = rules advisory only
```

`validate_command_args(command, args)` (in `lollms_command_schema.py`) runs the
declarative checks and returns a list of human-readable error strings — empty
when the arguments are valid. It enforces:

- `mandatory` parameters (from the normalized `parameters` list);
- `required_any` (or `required`): at least one named argument must be non-empty;
- `pattern` / `min_length` / `max_length` / `choices`, each keyed by parameter name;
- `custom`: **only reported**, never invoked — the binding (which owns the
  callable) resolves and runs it if it wants to.

`normalize_command(...)` exposes the normalized block as `command["validate"]`
(or `None` when the command declares none), so a host can drive a form from it
without parsing `description.yaml` again.

---

## 2. How the manifest is exposed at runtime

### 2.1 On the binding itself — `self.description` and `get_command_help()`

`LollmsBaseBinding.__init__` loads the manifest from the binding folder into `self.description`:

```python
class LollmsBaseBinding(ABC):
    def __init__(self, binding_name, debug=False, **kwargs):
        ...
        self.binding_dir = self._get_binding_dir()          # folder of the concrete class
        self.description = self._load_description()          # parsed description.yaml (dict)
```

`get_command_help(command_name=None)` normalises the raw `commands` list into UI-ready help dicts — no binding-specific knowledge required:

```python
help_list = binding.get_command_help()          # every command
pull_help = binding.get_command_help("pull_model")  # one command
```

Each returned dict carries `name`, `title`, `description`, `parameters`, `output`, `callback`, `templates`, and **`invocable`** — `True` only when the binding actually exposes the method (`callable(getattr(self, name))`). UIs use `invocable` to grey out declared-but-missing commands.

### 2.2 Without instantiating the binding — `get_binding_desc()`

For discovery (the wizard, a UI listing bindings before one is chosen) the manifest is read directly from disk, with zero side effects:

```python
from lollms_client.lollms_bindings_utils import list_bindings, get_binding_desc

print(list_bindings("llm"))                       # ['claude', 'gemini', 'llama_cpp_server', ...]
desc = get_binding_desc("llama_cpp_server", "llm") # the parsed description.yaml dict
print([c["name"] for c in desc.get("commands", [])])
```

`get_binding_desc` first tries an optional lightweight `binding_config.py` (`get_binding_desc()`) loader, then falls back to a plain YAML read of `description.yaml`.

### 2.3 Through the manager — `get_available_bindings()`

```python
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

manager = LollmsLLMBindingManager()
bindings = manager.get_available_bindings()   # list of parsed descriptions + 'binding_name'
llama = next(b for b in bindings if b["binding_name"] == "llama_cpp_server")
global_fields  = llama.get("global_input_parameters", [])
profile_fields = llama.get("model_input_parameters", [])
commands       = llama.get("commands", [])
```

### 2.4 Through the headless config API — `lollms_config_api.py`

The terminal-free configuration engine (used by any GUI or REST backend) exposes the schema as pure functions:

| Function | Returns |
|---|---|
| `discover_bindings(modality)` | `[{"name": ...}, ...]` available binding folders |
| `get_binding_schema(binding_name, modality)` | Flat param schema (global + model, minus `model_name`) for auto-generated forms |
| `get_model_profile_schema(modality, binding_name)` | Only the per-profile params (`model_input_parameters`) |
| `get_binding_commands(modality, binding_name)` | The declared `commands` list |
| `get_configured_commands(config_map, modality, binding_alias)` | Commands enabled in a persisted config map |

---

## 3. The commands contract

A declared command `foo` is invoked as `binding.foo(**params)`. The binding author must therefore implement a method with that exact name. The convention across `llama_cpp_server` and `acestep_cpp` is:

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
        progress_callback({"status": "downloading", "message": part, "completed": 0, "total": 100})
    return {"status": True, "message": f"Successfully downloaded '{filename}'", "path": str(path)}
```

### 3.1 Return shape

Commands **return a dict**, typically:

```python
{"status": True,  "message": "Installed llama.cpp release 'b6000' successfully."}
{"status": False, "message": "Release lookup failed: ..."}
```

The runner (`_run_command_capture_output`) interprets the return value:

- `dict` with truthy `status`/`success` → **ok**.
- `dict` with `status is False` or a truthy `error` key → **failed** (the `message`/`error` text is surfaced).
- plain `bool` → that value is the outcome.
- anything else → treated as ok.

Commands should **never raise** for expected failures; return `{"status": False, "message": ...}` instead. The runner still catches unexpected exceptions and reports them.

### 3.2 The two injected hooks

When the runner introspects the method signature, it injects the hooks the method declares:

**`callback(data)`** (also named `progress_callback` in some bindings) — progress notifications. The payload is a dict like:

```python
{"status": "downloading", "message": "Downloading model.gguf", "completed": 42, "total": 100}
```

The CLI prints the message and percentage; a GUI can drive a progress bar. Declare the fields under `callback:` in the manifest so UIs know what to expect (`acestep_cpp` uses `stage` / `message` / `downloaded` / `total`; `llama_cpp_server` uses `status` / `completed` / `total`).

**`request_input(spec, timeout=...)`** — mid-command interactive prompts. The `spec` is:

```python
{
  "title": "Bind a vision projector",
  "message": "Select the model and the projector (mmproj) to associate.",
  "fields": [
    {"name": "model_name", "label": "Model to bind", "type": "select",
     "options": ["a.gguf", "b.gguf"], "required": True, "help": "2 found in the models folder."},
    {"name": "mmproj_name", "label": "Vision projector", "type": "text",
     "required": True, "help": "No mmproj files found — type the filename."},
  ],
}
```

Field `type` is one of `select`, `bool`, `int`/`number`, `float`, `text`/`textarea`. The hook returns `{field_name: value}` or `None` if the user cancels (the command treats that as a cancelled interaction). A command that declares `interactive: true` in the manifest relies on this hook to ask for optional parameters it needs mid-run.

### 3.3 Idempotent, self-describing commands

The `acestep_cpp` manifest documents the ideal: *"Every command below is idempotent and never raises: a failure is reported as `status: false` with an explanatory `message`."* Follow this — the wizard offers a **Modify parameters & re-run** action after every run, so commands will often be re-invoked.

---

## 4. How the consumers use the manifest

### 4.1 The CLI wizard (`lollms_config_cli_env.py`)

The wizard (`run_wizard_and_save`) uses the manifest throughout:

- **Adding a binding** (`_add_binding_flow` → `_configure_binding_instance`) prompts each `global_input_parameters` entry and writes `<MOD>_BINDINGS_<ALIAS>_<PARAM>` into the config map.
- **Adding a profile** (`_get_model_profile_schema` → `_configure_model_profile_parameters`) walks `model_input_parameters` (merging legacy `model_profiles_input_parameters`) and writes `<MOD>_PROFILES_<ALIAS>_<PARAM>`.
- **Running a command** (`_commands_menu` → `_execute_binding_command`):

```
┌─ Commands ─────────────────────────────────────────────┐
│ Declared commands: N                                    │
│ ▶️ pull_model — Pull Model from Hugging Face            │
└─────────────────────────────────────────────────────────┘
```

The command lifecycle loops:

1. **Template picker** (`_choose_command_template`): if the command declares `templates`, the user picks one or "✍️ Use custom parameters".
2. **Collect parameters** (`_collect_command_params`): custom mode prompts every declared parameter; template mode treats the template as the full parameter set, defaults non-mandatory params from `default`, and only prompts missing mandatory ones.
3. **Summary** (`_render_command_summary`): shows the `Name | Value` table and asks Execute / Cancel.
4. **Run** (`_run_command_capture_output`): instantiate the binding (scoped to its alias via `_binding_config_from_alias`), introspect the method, inject `callback` / `request_input`, run it under captured stdout/stderr, interpret the return dict.
5. **Outcome** (`_render_command_outcome`): prints captured stdout/stderr and success/failure.
6. **Post-run**: **✅ Validate result (return)** or **🔁 Modify parameters & re-run** (loops back to step 1).

Alias scoping matters: `_binding_config_from_alias` builds the binding config **strictly from `<MOD>_BINDINGS_<ALIAS>_*`**, coercing values using the manifest's declared types. It never strips a catch-all prefix, so command keys, profile keys, and other bindings' parameters cannot leak in.

### 4.2 The GUI settings page (`lollms_code/gui/settings_page.py`)

The GUI loads the same `commands` list from the manifest (`_get_binding_commands_schema`), instantiates a temporary binding, and runs `getattr(binding, name)(**params, progress_callback=..., request_input=...)` inside `_open_binding_commands_dialog`. Because the command schema is manifest-derived, the GUI needs no per-binding code.

### 4.3 A host application

Any application can use the manifest to

- render a settings form from `global_input_parameters` (+ `model_input_parameters` for per-profile forms) — see `docs/BINDING_CUSTOM_MODEL_CONFIG.md`;
- render a "Maintenance" button per declared command;
- call `binding.get_command_help()` to get normalised command metadata (with `invocable`), and invoke the command by calling the binding method with the user's values.

No hard-coded binding knowledge is needed: the same loop works for every binding.

---

## 5. Worked example — `llama_cpp_server`

The `llama_cpp_server` manifest declares 8 commands:

| Command | Purpose | Interactive | Templates |
|---|---|---|---|
| `pull_model` | Download a GGUF (and optional mmproj) from HF | no | yes (many models) |
| `bind_multimodal_model` | Explicitly bind a GGUF to an mmproj projector | yes | no |
| `unload_model` | Stop a running model server | no | no |
| `update` | Reinstall the latest llama.cpp binaries | no | no |
| `binary_info` | Diagnose the installed binary (glibc, etc.) | no | no |
| `build_from_source` | Clone + compile llama-server with CMake | no | no |
| `list_binary_versions` | List available release tags + host compatibility | no | no |
| `install_binary_version` | Install a specific release tag | yes | no |

`pull_model` is the canonical example of a command with parameters, return, callback, and templates:

- **parameters** — `repo_id` (mandatory), `filename` (mandatory), `mmproj_repo_id`, `mmproj_filename`.
- **output** — `{status, message}`.
- **callback** — `{status, completed, total}`.
- **templates** — one-click presets (Magistral, Qwen3-VL, DeepSeek V3, Unsloth split-quant repos, …).

`bind_multimodal_model` is the canonical example of an **interactive** command: it declares `interactive: true` and two optional parameters (`model_name`, `mmproj_name`). When left blank, the binding calls the injected `request_input` with dropdowns built from the models and projectors on disk, so the command turns "type two exact filenames" into two dropdowns.

`install_binary_version` shows the same pattern for releases: a `select` field filled from `list_binary_versions()`.

### `acestep_cpp` — a TTM example

The `acestep_cpp` (text-to-music) manifest uses a different `callback` vocabulary (`stage`, `message`, `downloaded`, `total`) and declares commands such as `check_installation`, `install_python_dependencies`, `download_weights` (with templates for `turbo` / `sft` / `base` / `xl-turbo`), `install_engine`, `setup`, `get_zoo`, `install_model`, and `download_from_zoo`. It illustrates that the command schema is binding-agnostic: only the declared parameter/output/callback field names change.

---

## 6. Authoring checklist

When adding a binding or a command:

1. **Declare the tiers** in `description.yaml`: `global_input_parameters`, `model_input_parameters` (canonical), and `commands`. Recover an existing manifest via `git show HEAD:<path>` if it gets damaged — never regenerate it.
2. **For each command**, set `name`, `title`, `description`, `parameters` (with `type`, `mandatory`, `default`, `options`), document `output` and `callback`, and declare `validate:` rules when the command has non-trivial argument constraints (§1.5). `callback` fields. Add `templates` for one-click presets when useful. Mark `interactive: true` if the command will collect parameters mid-run.
3. **Implement the method** on the binding with the matching name and parameter names, returning `{"status": bool, "message": str, ...}`. Accept `callback`/`progress_callback` and `request_input` (as optional kwargs) if declared.
4. **Keep commands idempotent and non-raising** for expected failures.
5. **Scope by alias** — never build binding config from a catch-all prefix strip; rely on `_binding_config_from_alias`.

---

## 7. Profile commands (`profile_commands:`)

So far a *binding command* acts on the **binding instance** (install the runtime,
download a model, unload, …). But many operations act on a **single model
profile** — they read or change that profile's configuration or drive a
profile-specific feature:

- a TTS model may **clone a voice** by uploading/recording a clip, or require the
  user to **pick from a static voice catalogue**;
- an image generator may expose **per-profile style/LoRA selection**;
- a music generator may let the user **choose a preset/song template**;
- an LLM profile may carry **per-profile tuning knobs** the user can change with
  one click.

These are **profile commands**, declared in a peer block **`profile_commands:`**
of the same `description.yaml`:

```yaml
profile_commands:
  - name: upload_voice          # ⇒ binding.upload_voice(profile=<profile>, **params)
    title: Upload / Clone Voice
    description: "Register a reference clip to clone a voice for THIS profile."
    parameters:
      - name: voice_path
        type: audio             # rich type → UI can offer an audio picker / recorder
        widget: audio-recorder  # optional explicit widget hint
        mandatory: true
      - name: voice_name
        type: str
        mandatory: false
    output:
      - name: status
        type: bool
      - name: message
        type: str
    co_commands:
      - method: list_voices_for_profile     # hook receives the profile

  - name: set_voice
    title: Set Profile Voice
    parameters:
      - name: voice
        type: voice
        options_from: list_voices_for_profile   # dynamic, profile-aware
        mandatory: true
    co_commands:
      - method: list_voices_for_profile
```

### 7.1 The invocation contract

A profile command `foo` is invoked as:

```python
binding.foo(profile=<profile dict>, **params)
```

- The **full profile dict** is passed as the `profile` keyword argument. The
  runner injects it only when the method signature declares a `profile`
  parameter (or accepts `**kwargs`), so a method that does not care about the
  profile still works unchanged.
- The profile dict aggregates every per-profile config key (lower-cased) plus an
  `alias` entry — e.g. `{"alias": "my_voice", "binding_alias": "xtts1",
  "model_name": "xtts_v2", "voice": "af_heart", ...}`.
- The rest of the contract (return shape, `callback`/`progress_callback`,
  `request_input`, `interactive`, `templates`) is **identical** to binding
  commands.

### 7.2 Dynamic, profile-aware parameter hooks

Parameters may compute their **options** or **default** at runtime — and those
hooks receive the whole profile so they know which model they act for:

| Param key | Meaning |
|---|---|
| `options_from: <method>` | Name of a binding method that returns the option list (list, tuple or dict). Called with `profile=` when it accepts it. |
| `default_from: <method>` | Name of a binding method that computes the default value (e.g. the profile's current voice). Called with `profile=`. |
| `show_if: {other: value\|[values]}` | Conditional visibility (AND across keys). |
| `widget: <name>` | Optional explicit widget hint (e.g. `audio-recorder`). |
| `is_secret: true` | Render as a masked field. |

The hooks are dispatched through `lollms_command_schema.invoke_profile_aware(fn,
profile)`, which inspects the signature and forwards `profile` only when the
callable accepts it. A `co_command`/`co_commands` entry may likewise name a
profile-aware method (e.g. `list_voices_for_profile`) to render live context.

```python
class XTTSClientBinding(LollmsTTSBinding):
    def list_voices_for_profile(self, profile=None):
        return self.list_voices()            # receives the profile

    def set_voice(self, voice, profile=None):
        ...                                   # update the profile's voice
```

### 7.3 Parameter type vocabulary (cross-binding)

The same normalized vocabulary applies to binding **and** profile commands so a
UI knows how to render each control:

| Type | UI hint |
|---|---|
| `str`, `int`, `float`, `bool` | text / number / switch |
| `file`, `dir` | file / directory picker |
| `audio` | audio picker **or recorder** (pair with `widget: audio-recorder`) |
| `image` | image picker / preview |
| `voice` | voice id from a catalogue (like `select`, with preview) |
| `select` | closed dropdown (static `options` or dynamic `options_from`) |
| `multiselect` | several values from a closed choice |
| `password` | masked input |
| `textarea` | multi-line text |
| `json` | editable JSON blob |
| `color` | colour value |

### 7.4 Rich output envelope (`outputs`)

A command may keep the simple `{"status": bool, "message": str}` contract and
**additionally** return a rich `outputs` list so an advanced UI can render
media, files, or live option lists. Every entry is a small dict with a `type`
from this cross-binding vocabulary:

| Output `type` | Documented keys |
|---|---|
| `text` | `{type, text, title?}` |
| `markdown` | `{type, markdown, title?}` |
| `json` | `{type, value, title?}` |
| `table` | `{type, columns?, rows: [...]}` |
| `file`, `path` | `{type, path, label?, mime?}` |
| `url`, `link` | `{type, url, href?, label?}` |
| `image` | `{type, src\|path\|data, mime?, label?, width?, height?}` |
| `audio` | `{type, src\|path\|data, mime?, label?, sample_rate?, duration_s?}` |
| `video` | `{type, src\|path\|data, mime?, label?, poster?}` |
| `options` | `{type, name, options: [{value, label?, preview?}], selected?, target_param?, label?}` |
| `action` | `{type, action, label?, args?}` |
| `progress` | `{type, stage?, message?, completed?, total?, percent?}` |

Example: a voice-clone command returns both a playable reference clip and a
suggested follow-up action:

```python
return {
    "status": True,
    "message": f"Voice '{assigned}' uploaded.",
    "outputs": [
        {"type": "text",  "text": f"Voice '{assigned}' uploaded."},
        {"type": "audio", "path": str(voice_file), "label": "Reference clip"},
        {"type": "action", "action": "set_profile_param",
         "args": {"profile": profile.get("alias"), "parameter": "voice", "value": assigned}},
    ],
}
```

A `set_voice` command returns the live `options` list so a UI can refresh its
dropdown immediately:

```python
{"status": True, "message": "Voice selected.",
 "outputs": [{"type": "options", "name": "voice", "selected": voice,
              "options": [{"value": v, "label": v} for v in voices]}]}
```

The helpers `extract_rich_outputs(result)` and `is_command_success(result)` in
`lollms_command_schema` let any front-end consume the envelope uniformly.

### 7.5 How the consumers handle profile commands

- **`LollmsBaseBinding.get_profile_command_help(command_name=None)`** returns the
  normalized `profile_commands` (each with `scope="profile"`), mirroring
  `get_command_help()` for binding commands.
- **`lollms_config_api.get_profile_commands(modality, binding_name)`** returns the
  profile-command declarations; `get_binding_commands` now returns only the
  binding-scope commands (each entry carries a `scope` field).
- **CLI wizard**: the *Edit profile* menu gains an **⚙️ Run profile commands** entry
  (`_profile_commands_menu` → `_execute_binding_command(..., profile=...)`).
  Parameter collection uses the profile-aware resolvers and the outcome renderer
  prints the rich `outputs` legibly.
- **lollms-code GUI**: the command dialog merges both scopes, shows a **profile
  selector** when profile commands exist, renders dedicated widgets for the rich
  parameter types, forwards the profile to hooks and to the command, and renders
  the rich `outputs` (audio player, image, download link, option list, table).
- **lollms-code voice (audio) mode**: `cli_voice._resolve_selected_voice` reads
  the active TTS profile's voice (`voice_id` for audio.cpp, `voice`/`voice_name`
  for others) and wraps the TTS binding in `_VoiceSelectingTTS`, which injects
  `voice=<selected>` into every `generate_audio(text)` call when the binding
  accepts a `voice` parameter. Selecting a voice in the profile (the **Set
  Profile Voice** profile command) therefore drives voice-mode speech everywhere;
  the prompt-audio cache key follows the voice so a change invalidates it.

---

## Quick reference

| Need | Where |
|---|---|
| Manifest file | `src/lollms_client/<modality>_bindings/<binding>/description.yaml` |
| Global params | `global_input_parameters` → `binding_config` |
| Per-model params | `model_input_parameters` (legacy `model_profiles_input_parameters` merged) → profile kwargs |
| Binding commands | `commands[]` → `binding.<name>(**params)` |
| Profile commands | `profile_commands[]` → `binding.<name>(profile=<profile>, **params)` |
| Command schema module | `lollms_client.lollms_command_schema` (normalizers, vocabularies, profile-aware hooks, rich outputs) |
| Help on the instance | `binding.get_command_help()` / `binding.get_profile_command_help()` |
| Read manifest without instantiating | `lollms_bindings_utils.get_binding_desc(binding, modality)` |
| Discover binding names | `lollms_bindings_utils.list_bindings(modality)` |
| Manager | `LollmsLLMBindingManager().get_available_bindings()` |
| Headless schema / commands | `get_binding_schema`, `get_model_profile_schema`, `get_binding_commands`, `get_profile_commands` in `lollms_config_api.py` |
| Wizard command runner | `_commands_menu` / `_profile_commands_menu` → `_execute_binding_command` in `lollms_config_cli_env.py` |
| Return contract | `{"status": bool, "message": str, ...}` + optional rich `outputs[]` |
| Progress hook | `callback(data)` / `progress_callback(data)` with `status/message/completed/total` (or `stage/downloaded`) |
| Interactive hook | `request_input(spec)` with `{title, message, fields[]}` |
| Dynamic param hooks | `options_from` / `default_from` (profile-aware), `show_if`, `widget`, `is_secret` |
