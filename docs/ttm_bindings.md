
# Text-To-Music (TTM) Bindings

`lollms_client` ships a unified **Text-To-Music** layer: a single abstract
contract (`LollmsTTMBinding`) implemented by many backends (cloud APIs, local
Diffusers daemons, `acestep.cpp`, Replicate, etc.). You write the same call
once and swap the backend by changing the binding name.

---

## 1. Architecture

```
LollmsTTMBindingManager            (src/lollms_client/lollms_ttm_binding.py)
        │  create_binding(binding_name, **ctor_kwargs)
        ▼
LollmsTTMBinding (abstract)
        │  generate_music / generate_song / generate_song_from_lyrics / generate_video
        ▼
ttm_bindings/<binding_name>/__init__.py   (concrete subclass)
        └─ description.yaml                 (UI metadata + parameter schema)
```

Every binding lives in `src/lollms_client/ttm_bindings/<dir>/` and contains:

| File | Purpose |
|------|---------|
| `__init__.py` | The `LollmsTTMBinding` subclass implementation. |
| `description.yaml` | Declarative schema the manager/UI reads to build forms: `input_parameters`, `generate_music_parameters`, `model_input_parameters`, `commands`, `presets`. |

Binding discovery is automatic — any sub-package with a `LollmsTTMBinding`
subclass is listed by `LollmsTTMBindingManager.get_available_bindings()`.

> ⚠️ The directory name is **not** always the binding name. `create_binding()`
> takes the `binding_name` declared in `description.yaml`. Known mismatches:
>
> | Directory | `binding_name` |
> |-----------|----------------|
> | `replicate` | `replicate_ttm` |
> | `suno_ttm` | `suno` |
> | `stability_ai` | `stability_ai_ttm` |
> | `beatoven_ai` | `beatoven_ai_ttm` |
> | `topmediai` | `topmediai_ttm` |

---

## 2. The abstract contract

`LollmsTTMBinding.__init__(self, binding_name: str, **kwargs)` — subclasses
forward their constructor arguments (api keys, host/port, model name…) to
`super().__init__()`.

The methods a binding may implement (all return file paths / bytes for audio):

| Method | Purpose |
|--------|---------|
| `generate_music(prompt, duration, **kw)` | Instrumental / ambient music from a text prompt. |
| `generate_song(description, lyrics, duration, **kw)` | Full song (vocals + instrumentation) from a description and lyrics. |
| `generate_song_from_lyrics(lyrics, **kw)` | Song where the style is inferred from the lyrics. |
| `generate_video(prompt, ..., num_frames, fps, **kw)` | Audio-visual clip (music-video / TTV). Not every backend supports it. |

Model-management helpers available on every binding (backed by the zoo):

| Method | Purpose |
|--------|---------|
| `list_models()` | List locally available models for this binding. |
| `get_zoo()` | Return the zoo catalogue of installable models. |
| `download_from_zoo(...)` / `install_model(...)` / `pull_model(...)` | Fetch and install a model into the local cache. |

Manager API: `LollmsTTMBindingManager.get_available_bindings()` lists creatable
binding names, and `create_binding(binding_name, **kwargs)` instantiates one.

Capability flags exposed by each binding let you feature-detect at runtime (see
`description.yaml` → `generate_music_parameters` / `generate_video_parameters`).

---

## 3. Binding catalogue

### `diffusers` (local, recommended)
Runs a **shared singleton daemon** on loopback (default `127.0.0.1:9637`) so
multiple processes/threads share one loaded model with dynamic queueing.
Supports MiniMax Music 3, Stable Audio Open, AudioLDM2.

```yaml
global_input_parameters:
  host, port, auto_start_server, wait_for_server, service_key, venv_path, cache_dir
model_input_parameters:
  model_name, num_inference_steps, guidance_scale, duration
commands:
  install_model / pull_model (Hugging Face model ID)
```

Presets: `minimax_music_3` (≤5 min full songs), `stable_audio_open` (44.1 kHz
stereo, 30 s), `audioldm2_music` (diverse textures, 15 s).

### `suno` (cloud API, dir `suno_ttm`)
High-quality hosted song generation. Requires an API key; supports
description + lyrics + duration. Best for "radio-ready" vocals.
*(directory: `suno_ttm/`)*

### `mozart_ai` (cloud API)
Prompt-driven generation via Mozart AI. Key-based authentication.

### `stability_ai_ttm` (cloud API, dir `stability_ai`)
Stable Audio via the Stability AI REST endpoint. Prompt + duration.
*(directory: `stability_ai/`)*

### `replicate_ttm` (cloud, model-agnostic, dir `replicate`)
Runs any Replicate model. `model_name` picks the model+version:

- `meta/musicgen:...` — instrumental MusicGen
- `suno-ai/bark:...` — Bark (speech + music)
- `joehoover/musicgen-melody:...` — melody-conditioned MusicGen

`generate_music_parameters`: `prompt`, `duration` (default 8 s), `temperature`,
`top_p`. The binding starts a job and **polls** until the result is ready.

### `topmediai_ttm` (cloud, synchronous, dir `topmediai`)
Single-request API returning the result immediately. `prompt`, `duration`
(default 30 s). Fast and simple.

### `beatoven_ai_ttm` (cloud API, dir `beatoven_ai`)
Beatoven.ai background-music generation for video/podcast beds.


### `acestep_cpp` (local, native)
Pure C++/GGML music inference. Includes a CLI (`python -m
lollms_client.ttm_bindings.acestep_cpp ...`). Good for offline, no-GPU-on-cloud
usage; model files fetched from Hugging Face.

### Non-registered / internal packages
Two directories under `ttm_bindings/` do **not** declare a `binding_name` and
are therefore not part of the standard string-keyed catalogue:

- `audiocraft/` — legacy Meta AudioCraft wrapper; uses an internal
  `BindingName` enum instead of the string-binding convention.
- `lollms/` — internal helper package, not a standalone binding.

---

## 4. Choosing a backend

| Need | Binding |
|------|---------|
| Full songs with vocals | `suno`, `diffusers` (MiniMax Music 3) |
| Instrumental / SFX | `replicate_ttm` (MusicGen), `stability_ai_ttm`, `audioldm2` preset |
| Mellow background beds | `beatoven_ai_ttm` |
| Offline / CPU | `acestep_cpp` |
| Arbitrary open model | `replicate_ttm` |
| Simplest cloud call | `topmediai_ttm` |

---

## 5. Parameter portability notes

- **Duration is the #1 silent-drop trap.** Callers should use the generic
  contract (`duration`, or `num_frames` + `fps`). Some bindings historically
  ignored `num_frames`; check the binding's `description.yaml`.
- **Some servers hard-clamp output** (e.g. a MiniMax H3 server always returned
  ~4.46 s regardless of request). An *overshoot on a shorter request* is the
  diagnostic signature — no client param can change it.
- **`generate_video`** is optional; guard with a capability check.

---

## 6. Quick example

See `docs/ttm_example.py` — a runnable script that lists bindings, creates one,
and generates music. Key snippet:

```python
from lollms_client.lollms_ttm_binding import LollmsTTMBindingManager

manager = LollmsTTMBindingManager()                       # discovers bindings
ttm = manager.create_binding(
    "diffusers",
    host="127.0.0.1", port=9637, auto_start_server=True,
    model_name="MiniMaxAI/MiniMax-Music3",
)
out = ttm.generate_music("warm lo-fi jazz, vinyl crackle, rainy window", duration=30)
print("Saved:", out)
```
